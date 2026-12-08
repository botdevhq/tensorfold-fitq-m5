// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 Metal 4 / Metal 3.1 direct-to-INT8 trellis unpack & matvec kernels for mlx_tf.
// Covers all 7 FITQ 1.0 code types:
//   0: t2   (2.0 bpw, SyAv)
//   1: t2p5 (2.5 bpw, SyAv)
//   2: t3   (3.0 bpw, SyAv)
//   3: t3p5 (3.5 bpw, Split-Trellis q2, f=2)
//   4: t4   (4.0 bpw, Split-Trellis q3, f=2)
//   5: t5   (5.0 bpw, Split-Trellis q3, f=3)
//   6: t6   (6.0 bpw, Split-Trellis q3, f=4)

#include <metal_stdlib>
using namespace metal;

constant uint SYA_K[4]   = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
constant uint FITQ_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
constant uint FITQ_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

struct FitqCodeSpec {
    uint kS;
    uint L;
    uint kS_c;
    uint f_bits;
    uint is_split;
    uint is_q2;
    uint sc;
    uint delta;
    float centre;
};

inline FitqCodeSpec fitq_get_spec(uint code_id) {
    FitqCodeSpec s;
    switch (code_id) {
        case 0u: s = {  8u, 32u, 0u, 0u, 0u, 0u, 0u, 0u, 32347.0f / 256.0f }; break; // t2
        case 1u: s = { 10u, 32u, 0u, 0u, 0u, 0u, 0u, 0u, 32347.0f / 256.0f }; break; // t2p5
        case 2u: s = { 12u, 32u, 0u, 0u, 0u, 0u, 0u, 0u, 32347.0f / 256.0f }; break; // t3
        case 3u: s = { 14u, 24u, 6u, 2u, 1u, 1u, 1u, 4u,  5376.0f / 256.0f }; break; // t3p5
        case 4u: s = { 16u, 32u, 8u, 2u, 1u, 0u, 1u, 4u,  7296.0f / 256.0f }; break; // t4
        case 5u: s = { 20u, 32u, 8u, 3u, 1u, 0u, 4u, 7u, 29312.0f / 256.0f }; break; // t5
        default: s = { 24u, 32u, 8u, 4u, 1u, 0u, 4u, 3u, 28800.0f / 256.0f }; break; // t6
    }
    return s;
}

// Extract L-bit MSB-first tail-biting window at step t from words[0..nw-1] covering B = ns * k_step bits.
inline uint fitq_extract_window(device const uint* words, uint nw, uint B, uint k_step, uint L, uint t) {
    int raw_s0 = int((t + 1u) * k_step) - int(L);
    int rem = raw_s0 % int(B);
    uint s0 = uint(rem < 0 ? rem + int(B) : rem);
    if (B == 32u * nw) {
        uint j = s0 >> 5u;
        uint off = s0 & 31u;
        uint w0 = words[j];
        uint w1 = words[(j + 1u < nw) ? (j + 1u) : 0u];
        ulong comb = (ulong(w0) << 32u) | ulong(w1);
        uint sh = 64u - off - L;
        ulong mask = (L == 32u) ? 0xFFFFFFFFull : ((1ull << L) - 1ull);
        return uint((comb >> sh) & mask);
    }
    uint acc = 0u;
    for (uint k = 0u; k < L; ++k) {
        uint p = s0 + k;
        if (p >= B) p -= B;
        uint bit = (words[p >> 5u] >> (31u - (p & 31u))) & 1u;
        acc = (acc << 1u) | bit;
    }
    return acc;
}

inline uint fitq_extract_fine(device const uint* wf, uint f_bits, uint t) {
    if (f_bits == 2u) {
        return (wf[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
    }
    if (f_bits == 4u) {
        return (wf[t >> 1u] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    }
    // f_bits == 3
    uint g = t >> 3u;
    uint s = t & 7u;
    switch (s) {
        case 0u: return wf[3u * g] & 0x07070707u;
        case 1u: return (wf[3u * g] >> 3u) & 0x07070707u;
        case 2u: return wf[3u * g + 1u] & 0x07070707u;
        case 3u: return (wf[3u * g + 1u] >> 3u) & 0x07070707u;
        case 4u: return wf[3u * g + 2u] & 0x07070707u;
        case 5u: return (wf[3u * g + 2u] >> 3u) & 0x07070707u;
        case 6u: return ((wf[3u * g] >> 6u) & 0x03030303u) | ((wf[3u * g + 1u] >> 4u) & 0x04040404u);
        default: return ((wf[3u * g + 1u] >> 7u) & 0x01010101u) | ((wf[3u * g + 2u] >> 5u) & 0x06060606u);
    }
}

// Decode 4 uint8 values (packed as little-endian bytes in u32) for step t of a ring.
inline uint fitq_decode_step_u32(device const uint* words, uint nw, uint ns, uint code_id, uint t) {
    FitqCodeSpec sp = fitq_get_spec(code_id);
    if (sp.is_split != 0u) {
        uint B_c = ns * sp.kS_c;
        uint W_c = (B_c + 31u) >> 5u;
        uint state = fitq_extract_window(words, W_c, B_c, sp.kS_c, sp.L, t);
        uint f = fitq_extract_fine(words + W_c, sp.f_bits, t);
        uint A = state * FITQ_K0[t & 3u];
        uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
        if (sp.is_q2 == 0u) {
            uint B_ = state * FITQ_K1[t & 3u];
            c = c + (B_ & 0x0F0F0F0Fu);
        }
        return sp.sc * c + sp.delta * f;
    } else {
        uint B = ns * sp.kS;
        uint state = fitq_extract_window(words, nw, B, sp.kS, sp.L, t);
        uint r1 = state * SYA_K[t & 3u];
        return (r1 & 0x87878787u) * 0x11u + r1;
    }
}

struct RingParams {
    uint n_rings;
    uint nvals;
    uint nw;
    uint code_id;
};

// Kernel 1: Decode n_rings rings of nvals u8 values -> out_q [n_rings, nvals] (and optional signed int8 q-128).
kernel void fitq_decode_rings_u8(
    device const uint* words    [[buffer(0)]],
    device uchar* out_q         [[buffer(1)]],
    device char* out_i8         [[buffer(2)]],
    constant RingParams& p      [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint ns = p.nvals >> 2u;
    uint t = gid.x;
    uint ring = gid.y;
    if (t >= ns || ring >= p.n_rings) return;

    uint r = fitq_decode_step_u32(words + ring * p.nw, p.nw, ns, p.code_id, t);
    uint base = ring * p.nvals + (t << 2u);
    uchar q0 = uchar(r & 0xFFu);
    uchar q1 = uchar((r >> 8u) & 0xFFu);
    uchar q2 = uchar((r >> 16u) & 0xFFu);
    uchar q3 = uchar((r >> 24u) & 0xFFu);
    out_q[base + 0u] = q0;
    out_q[base + 1u] = q1;
    out_q[base + 2u] = q2;
    out_q[base + 3u] = q3;
    out_i8[base + 0u] = char(int(q0) - 128);
    out_i8[base + 1u] = char(int(q1) - 128);
    out_i8[base + 2u] = char(int(q2) - 128);
    out_i8[base + 3u] = char(int(q3) - 128);
}

struct TileMatParams {
    uint N;
    uint K;
    uint W;
    uint code_id;
    float unit;
};

// Kernel 2: Decode 16x16 tiled packed matrix -> rotated FP32 weights [N, K].
kernel void fitq_decode_tiles_f32(
    device const uint* streams  [[buffer(0)]],
    device const half* s_row    [[buffer(1)]],
    device float* out_w         [[buffer(2)]],
    constant TileMatParams& p   [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint t = gid.x; // 0..63 (step inside 256-val 16x16 tile)
    uint tile_idx = gid.y;
    uint kt = p.K >> 4u;
    uint total_tiles = (p.N >> 4u) * kt;
    if (t >= 64u || tile_idx >= total_tiles) return;

    uint tr = tile_idx / kt;
    uint tc = tile_idx - tr * kt;
    uint r = fitq_decode_step_u32(streams + tile_idx * p.W, p.W, 64u, p.code_id, t);
    FitqCodeSpec sp = fitq_get_spec(p.code_id);

    uint local_row = t >> 2u;       // 0..15 (since 16 cols / 4 vals per step = 4 steps per row)
    uint local_col = (t & 3u) << 2u; // 0, 4, 8, 12
    uint row = (tr << 4u) + local_row;
    uint col = (tc << 4u) + local_col;
    float sr = float(s_row[row]);

    float v0 = (float(r & 0xFFu) - sp.centre) * p.unit;
    float v1 = (float((r >> 8u) & 0xFFu) - sp.centre) * p.unit;
    float v2 = (float((r >> 16u) & 0xFFu) - sp.centre) * p.unit;
    float v3 = (float((r >> 24u) & 0xFFu) - sp.centre) * p.unit;
    out_w[row * p.K + col + 0u] = v0 * sr;
    out_w[row * p.K + col + 1u] = v1 * sr;
    out_w[row * p.K + col + 2u] = v2 * sr;
    out_w[row * p.K + col + 3u] = v3 * sr;
}

// Kernel 3: Fused direct-to-INT8 trellis unpack + matrix-vector product y[N] = W_rot[N,K] @ x[K].
// Uses signed int8 qs = q - 128 directly with zero lookup tables and single row-scale/centre bias fusion.
// Dispatch: grid = (N/16, 1, 1), threadgroup = (16, 4, 1) -> 64 threads per 16-row tile strip.
kernel void fitq_matvec_int8_f32(
    device const uint* streams  [[buffer(0)]],
    device const half* s_row    [[buffer(1)]],
    device const float* x       [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant TileMatParams& p   [[buffer(4)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint3 tid                   [[thread_position_in_threadgroup]]
) {
    uint tr = tgid.x;
    uint local_row = tid.x; // 0..15
    uint lane = tid.y;      // 0..3 (4 steps of 4 cols = 16 cols per tile)
    uint row = (tr << 4u) + local_row;
    if (row >= p.N) return;

    FitqCodeSpec sp = fitq_get_spec(p.code_id);
    uint kt = p.K >> 4u;
    uint t = (local_row << 2u) + lane; // step index inside 16x16 tile

    float dot_s = 0.0f;
    float sum_x = 0.0f;
    for (uint tc = 0u; tc < kt; ++tc) {
        uint tile_idx = tr * kt + tc;
        uint r = fitq_decode_step_u32(streams + tile_idx * p.W, p.W, 64u, p.code_id, t);
        uint col = (tc << 4u) + (lane << 2u);
        float x0 = x[col + 0u];
        float x1 = x[col + 1u];
        float x2 = x[col + 2u];
        float x3 = x[col + 3u];
        char q0 = char(int(r & 0xFFu) - 128);
        char q1 = char(int((r >> 8u) & 0xFFu) - 128);
        char q2 = char(int((r >> 16u) & 0xFFu) - 128);
        char q3 = char(int((r >> 24u) & 0xFFu) - 128);
        dot_s += float(q0) * x0 + float(q1) * x1 + float(q2) * x2 + float(q3) * x3;
        sum_x += x0 + x1 + x2 + x3;
    }

    threadgroup float tg_dot[16][4];
    threadgroup float tg_sum[16][4];
    tg_dot[local_row][lane] = dot_s;
    tg_sum[local_row][lane] = sum_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        float td = tg_dot[local_row][0] + tg_dot[local_row][1] + tg_dot[local_row][2] + tg_dot[local_row][3];
        float ts = tg_sum[local_row][0] + tg_sum[local_row][1] + tg_sum[local_row][2] + tg_sum[local_row][3];
        float sr = float(s_row[row]);
        // (q - centre) = (q - 128) + (128 - centre)
        y[row] = (td + (128.0f - sp.centre) * ts) * p.unit * sr;
    }
}

// ============================================================================
// Ergo-FITQ Full-Model Inference Kernels (Embedding, RHT, Batched Packed/Plain8, MoE)
// ============================================================================

struct FitqEmbedParams {
    uint rows;
    uint hidden;
    float eps;
    uint pad;
};

// Zero-copy int8row token embedding lookup -> FP32 residual stream + Layer 0 RMSNorm BF16.
kernel void fitq_embed_norm_int8_f32_bf16(
    device const uint* tokens      [[buffer(0)]],
    device const uchar* embed_u8   [[buffer(1)]],
    device const half* embed_scale [[buffer(2)]],
    device const float* norm0_w    [[buffer(3)]],
    device float* residual_out     [[buffer(4)]],
    device bfloat* h_out           [[buffer(5)]],
    constant FitqEmbedParams& p    [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint row = tgid.y;
    if (row >= p.rows) return;
    uint tok = tokens[row];
    uint H = p.hidden;
    float sc = float(embed_scale[tok]);
    ulong tok_base = ulong(tok) * H;
    device float* r_dst = residual_out + ulong(row) * H;
    device bfloat* h_dst = h_out + ulong(row) * H;

    float sq = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float v = float(int(embed_u8[tok_base + c]) - 128) * sc;
        r_dst[c] = v;
        sq = fma(v, v, sq);
    }
    float sg_s = simd_sum(sq);
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float tg_total;
    if (sg == 0u) {
        float t = simd_sum(lane < 8u ? sg_buf[lane] : 0.0f);
        if (lane == 0u) tg_total = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt(tg_total / float(H) + p.eps);

    for (uint c = uint(tid); c < H; c += 256u) {
        h_dst[c] = bfloat(r_dst[c] * inv_rms * norm0_w[c]);
    }
}

struct FitqRhtParams {
    uint rows;
    uint dim;
    uint block;       // power of 2 <= 1024
    uint has_sign;
    uint apply_relu2;
    uint add_res;
    uint pad0;
    uint pad1;
};

inline void fitq_tg_fwht(threadgroup float* buf, uint block, uint tid, uint nt) {
    if (block <= 1u) return;
    uint half_pairs = block >> 1u;
    for (uint h = 1u; h < block; h <<= 1u) {
        for (uint k = tid; k < half_pairs; k += nt) {
            uint grp = k / h;
            uint j = k - grp * h;
            uint i0 = grp * (h << 1u) + j;
            uint i1 = i0 + h;
            float a = buf[i0];
            float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Input rotation U(x) = FWHT(diag(sign_in) * x) / sqrt(block) : BF16 -> F32.
// Grid: (dim / block, rows, 1), TG: (256, 1, 1).
kernel void fitq_rht_in_bf16_to_f32(
    device const bfloat* x_in   [[buffer(0)]],
    device const uchar* signs   [[buffer(1)]],
    device float* y_out         [[buffer(2)]],
    constant FitqRhtParams& p   [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint blk = tgid.x;
    uint row = tgid.y;
    if (row >= p.rows) return;
    uint base = blk * p.block;
    if (base >= p.dim) return;

    threadgroup float buf[1024];
    ulong roff = ulong(row) * p.dim;
    for (uint j = tid; j < p.block; j += 256u) {
        uint idx = base + j;
        float v = float(x_in[roff + idx]);
        if (p.has_sign != 0u && (((signs[idx >> 3u] >> (idx & 7u)) & 1u) != 0u)) v = -v;
        buf[j] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fitq_tg_fwht(buf, p.block, tid, 256u);
    float inv_s = (p.block > 1u) ? rsqrt(float(p.block)) : 1.0f;
    for (uint j = tid; j < p.block; j += 256u) {
        y_out[roff + base + j] = buf[j] * inv_s;
    }
}

// Output unrotation V^T(z) = diag(out_signs) * FWHT(z) / sqrt(block) : F32 -> BF16.
// Grid: (dim / block, rows, 1), TG: (128, 1, 1).
kernel void fitq_rht_out_f32_to_bf16(
    device const float* x_in    [[buffer(0)]],
    device const uchar* signs   [[buffer(1)]],
    device bfloat* y_out        [[buffer(2)]],
    constant FitqRhtParams& p   [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint blk = tgid.x;
    uint row = tgid.y;
    if (row >= p.rows) return;
    ulong roff = ulong(row) * p.dim;
    if (p.block <= 1u) {
        uint idx = blk * 128u + tid;
        if (idx >= p.dim) return;
        float v = x_in[roff + idx];
        if (p.apply_relu2 != 0u) v = (v > 0.0f) ? (v * v) : 0.0f;
        if (p.add_res != 0u) {
            y_out[roff + idx] = bfloat(float(y_out[roff + idx]) + v);
        } else {
            y_out[roff + idx] = bfloat(v);
        }
        return;
    }
    uint base = blk * p.block;
    if (base >= p.dim) return;

    threadgroup float buf[1024];
    for (uint j = tid; j < p.block; j += 128u) {
        buf[j] = x_in[roff + base + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fitq_tg_fwht(buf, p.block, tid, 128u);
    float inv_s = (p.block > 1u) ? rsqrt(float(p.block)) : 1.0f;
    for (uint j = tid; j < p.block; j += 128u) {
        uint idx = base + j;
        float v = buf[j] * inv_s;
        if (p.has_sign != 0u && (((signs[idx >> 3u] >> (idx & 7u)) & 1u) != 0u)) v = -v;
        if (p.apply_relu2 != 0u) v = (v > 0.0f) ? (v * v) : 0.0f;
        if (p.add_res != 0u) {
            y_out[roff + idx] = bfloat(float(y_out[roff + idx]) + v);
        } else {
            y_out[roff + idx] = bfloat(v);
        }
    }
}

struct FitqMatmulParams {
    uint rows;
    uint N;
    uint K;
    uint W;
    uint code_id;
    float unit;
    uint pad0;
    uint pad1;
};

// Batched direct-to-INT8 trellis unpack + matmul y[rows, N] = x[rows, K] @ W_rot[N, K]^T.
// Processes up to 4 input rows per trellis decode pass (zero overhead at rows == 1).
// Grid: (N / 16, (rows + 3) / 4, 1), TG: (16, 4, 1).
kernel void fitq_matmul_packed_f32(
    device const uint* streams  [[buffer(0)]],
    device const half* s_row    [[buffer(1)]],
    device const float* x       [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant FitqMatmulParams& p [[buffer(4)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint3 tid                   [[thread_position_in_threadgroup]]
) {
    uint tr = tgid.x;
    uint m0 = tgid.y * 4u;
    if (m0 >= p.rows) return;
    uint m_cnt = min(4u, p.rows - m0);
    uint local_row = tid.x; // 0..15
    uint lane = tid.y;      // 0..3
    uint row = (tr << 4u) + local_row;
    if (row >= p.N) return;

    FitqCodeSpec sp = fitq_get_spec(p.code_id);
    uint kt = p.K >> 4u;
    uint t = (local_row << 2u) + lane;

    float dot_s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sum_x[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint tc = 0u; tc < kt; ++tc) {
        uint tile_idx = tr * kt + tc;
        uint r = fitq_decode_step_u32(streams + ulong(tile_idx) * p.W, p.W, 64u, p.code_id, t);
        float q0 = float(int(r & 0xFFu) - 128);
        float q1 = float(int((r >> 8u) & 0xFFu) - 128);
        float q2 = float(int((r >> 16u) & 0xFFu) - 128);
        float q3 = float(int((r >> 24u) & 0xFFu) - 128);
        uint col = (tc << 4u) + (lane << 2u);
        for (uint mi = 0u; mi < m_cnt; ++mi) {
            device const float* xm = x + ulong(m0 + mi) * p.K + col;
            float x0 = xm[0];
            float x1 = xm[1];
            float x2 = xm[2];
            float x3 = xm[3];
            dot_s[mi] = fma(q0, x0, fma(q1, x1, fma(q2, x2, fma(q3, x3, dot_s[mi]))));
            sum_x[mi] += x0 + x1 + x2 + x3;
        }
    }

    threadgroup float tg_dot[4][16][4];
    threadgroup float tg_sum[4][16][4];
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        tg_dot[mi][local_row][lane] = dot_s[mi];
        tg_sum[mi][local_row][lane] = sum_x[mi];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        float sr = float(s_row[row]) * p.unit;
        float bias_c = 128.0f - sp.centre;
        for (uint mi = 0u; mi < m_cnt; ++mi) {
            float td = tg_dot[mi][local_row][0] + tg_dot[mi][local_row][1] + tg_dot[mi][local_row][2] + tg_dot[mi][local_row][3];
            float ts = tg_sum[mi][local_row][0] + tg_sum[mi][local_row][1] + tg_sum[mi][local_row][2] + tg_sum[mi][local_row][3];
            y[ulong(m0 + mi) * p.N + row] = (td + bias_c * ts) * sr;
        }
    }
}

// Fast rotated plain8 matmul: W_rot[row, col] = (int(u8) - 128) * s_row[row].
// Grid: (N / 4, (rows + 3) / 4, 1), TG: (32, 4, 1).
kernel void fitq_matmul_plain8_f32(
    device const uchar4* u8_w   [[buffer(0)]],
    device const half* s_row    [[buffer(1)]],
    device const float4* x      [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant FitqMatmulParams& p [[buffer(4)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint3 tid                   [[thread_position_in_threadgroup]]
) {
    uint row = tgid.x * 4u + tid.y;
    uint m0 = tgid.y * 4u;
    if (row >= p.N || m0 >= p.rows) return;
    uint m_cnt = min(4u, p.rows - m0);
    uint k4 = p.K >> 2u;
    device const uchar4* w_row = u8_w + ulong(row) * k4;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint c = tid.x; c < k4; c += 32u) {
        uchar4 qw = w_row[c];
        float4 wf = float4(int4(qw) - 128);
        for (uint mi = 0u; mi < m_cnt; ++mi) {
            float4 xv = x[ulong(m0 + mi) * k4 + c];
            acc[mi] += dot(wf, xv);
        }
    }
    float sr = float(s_row[row]);
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        float tot = simd_sum(acc[mi]);
        if (tid.x == 0u) {
            y[ulong(m0 + mi) * p.N + row] = tot * sr;
        }
    }
}

// ============================================================================
// Indirect Routed MoE FITQ Kernels (Zero CPU Sync, Mixed Per-Expert Codes)
// ============================================================================

struct FitqExpertDesc {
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

struct FitqMoeParams {
    uint rows;
    uint top_k;
    uint N;
    uint K;
    uint shared_x;    // 1 = x is [rows, K] (shared across slots); 0 = x is [rows, top_k, K]
    uint apply_relu2;
    uint pad0;
    uint pad1;
};

// Per-expert input rotation U_e(x) for MoE down projection (each expert has its own sign_in).
// Grid: (K / block, top_k, rows), TG: (256, 1, 1).
kernel void fitq_moe_rht_in_f32(
    device const uchar* layer_buf    [[buffer(0)]],
    device const FitqExpertDesc* descs [[buffer(1)]],
    device const uint* moe_inds      [[buffer(2)]],
    device const float* x_in         [[buffer(3)]],
    device float* y_out              [[buffer(4)]],
    constant FitqMoeParams& p        [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint row = tgid.z;
    if (row >= p.rows || slot >= p.top_k) return;
    uint e = moe_inds[row * p.top_k + slot];
    FitqExpertDesc d = descs[e];
    uint block = d.rot_in;
    uint base = blk * block;
    if (base >= p.K) return;

    device const uchar* signs = layer_buf + d.sign_in_off;
    ulong ioff = (p.shared_x != 0u) ? (ulong(row) * p.K) : (ulong(row * p.top_k + slot) * p.K);
    ulong ooff = ulong(row * p.top_k + slot) * p.K;

    threadgroup float buf[1024];
    for (uint j = tid; j < block; j += 256u) {
        uint idx = base + j;
        float v = x_in[ioff + idx];
        if (block > 1u && (((signs[idx >> 3u] >> (idx & 7u)) & 1u) != 0u)) v = -v;
        buf[j] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fitq_tg_fwht(buf, block, tid, 256u);
    float inv_s = (block > 1u) ? rsqrt(float(block)) : 1.0f;
    for (uint j = tid; j < block; j += 256u) {
        y_out[ooff + base + j] = buf[j] * inv_s;
    }
}

// Indirect packed MoE matvec across all (row, slot) pairs with per-expert code_id / W / unit.
// Grid: (N / 16, top_k, rows), TG: (16, 4, 1).
kernel void fitq_moe_matmul_packed_f32(
    device const uchar* layer_buf    [[buffer(0)]],
    device const FitqExpertDesc* descs [[buffer(1)]],
    device const uint* moe_inds      [[buffer(2)]],
    device const float* x            [[buffer(3)]],
    device float* y                  [[buffer(4)]],
    constant FitqMoeParams& p        [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint3 tid                        [[thread_position_in_threadgroup]]
) {
    uint tr = tgid.x;
    uint slot = tgid.y;
    uint row = tgid.z;
    if (row >= p.rows || slot >= p.top_k) return;
    uint out_row = (tr << 4u) + tid.x;
    if (out_row >= p.N) return;

    uint e = moe_inds[row * p.top_k + slot];
    FitqExpertDesc d = descs[e];
    FitqCodeSpec sp = fitq_get_spec(d.code_id);

    device const uint* streams = (device const uint*)(layer_buf + d.streams_off);
    device const half* s_row = (device const half*)(layer_buf + d.s_row_off);
    device const float* xm = (p.shared_x != 0u) ? (x + ulong(row) * p.K) : (x + ulong(row * p.top_k + slot) * p.K);

    uint kt = p.K >> 4u;
    uint local_row = tid.x;
    uint lane = tid.y;
    uint t = (local_row << 2u) + lane;

    float dot_s = 0.0f;
    float sum_x = 0.0f;
    for (uint tc = 0u; tc < kt; ++tc) {
        uint tile_idx = tr * kt + tc;
        uint r = fitq_decode_step_u32(streams + ulong(tile_idx) * d.W, d.W, 64u, d.code_id, t);
        uint col = (tc << 4u) + (lane << 2u);
        float x0 = xm[col + 0u];
        float x1 = xm[col + 1u];
        float x2 = xm[col + 2u];
        float x3 = xm[col + 3u];
        float q0 = float(int(r & 0xFFu) - 128);
        float q1 = float(int((r >> 8u) & 0xFFu) - 128);
        float q2 = float(int((r >> 16u) & 0xFFu) - 128);
        float q3 = float(int((r >> 24u) & 0xFFu) - 128);
        dot_s = fma(q0, x0, fma(q1, x1, fma(q2, x2, fma(q3, x3, dot_s))));
        sum_x += x0 + x1 + x2 + x3;
    }

    threadgroup float tg_dot[16][4];
    threadgroup float tg_sum[16][4];
    tg_dot[local_row][lane] = dot_s;
    tg_sum[local_row][lane] = sum_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        float td = tg_dot[local_row][0] + tg_dot[local_row][1] + tg_dot[local_row][2] + tg_dot[local_row][3];
        float ts = tg_sum[local_row][0] + tg_sum[local_row][1] + tg_sum[local_row][2] + tg_sum[local_row][3];
        float sr = float(s_row[out_row]) * d.unit;
        y[ulong(row * p.top_k + slot) * p.N + out_row] = (td + (128.0f - sp.centre) * ts) * sr;
    }
}

// Per-expert output unrotation V_e^T(z) + optional ReLU^2 : F32 -> F32.
// Grid: (N / block, top_k, rows), TG: (128, 1, 1).
kernel void fitq_moe_rht_out_f32(
    device const uchar* layer_buf    [[buffer(0)]],
    device const FitqExpertDesc* descs [[buffer(1)]],
    device const uint* moe_inds      [[buffer(2)]],
    device const float* x_in         [[buffer(3)]],
    device float* y_out              [[buffer(4)]],
    constant FitqMoeParams& p        [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint row = tgid.z;
    if (row >= p.rows || slot >= p.top_k) return;
    uint e = moe_inds[row * p.top_k + slot];
    FitqExpertDesc d = descs[e];
    uint block = d.rot_out;
    uint base = blk * block;
    if (base >= p.N) return;

    device const uchar* signs = layer_buf + d.out_signs_off;
    ulong roff = ulong(row * p.top_k + slot) * p.N;

    threadgroup float buf[1024];
    for (uint j = tid; j < block; j += 128u) {
        buf[j] = x_in[roff + base + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fitq_tg_fwht(buf, block, tid, 128u);
    float inv_s = (block > 1u) ? rsqrt(float(block)) : 1.0f;
    for (uint j = tid; j < block; j += 128u) {
        uint idx = base + j;
        float v = buf[j] * inv_s;
        if (block > 1u && (((signs[idx >> 3u] >> (idx & 7u)) & 1u) != 0u)) v = -v;
        if (p.apply_relu2 != 0u) v = (v > 0.0f) ? (v * v) : 0.0f;
        y_out[roff + idx] = v;
    }
}
