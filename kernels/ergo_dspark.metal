// Amazon-FMR/Ergo-dspark Metal kernels:
//   - ergo_dspark_embed_bf16         : F32/BF16/F16 target tok_embeddings lookup -> BF16 [rows, hidden]
//   - ergo_dspark_markov_stage1      : Fused base_logits + Q8_0 markov_w2 @ markov_w1[prev_tok] + chunk argmax
//   - ergo_dspark_markov_stage2_conf : Final argmax -> draft_toks[step+1] + confidence_head sigmoid score
#include <metal_stdlib>
using namespace metal;

#define DSP_UNROLL _Pragma("clang loop unroll(full)")

struct DsparkEmbedParams {
    uint rows;
    uint hidden;
    uint embed_dtype; // 0 = bf16, 1 = f16, 2 = f32
};

kernel void ergo_dspark_embed_bf16(
    const device uint* tokens      [[buffer(0)]],
    const device uchar* embed_raw  [[buffer(1)]],
    device bfloat* out             [[buffer(2)]],
    constant DsparkEmbedParams& p  [[buffer(3)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]]
) {
    uint row = gid.y;
    uint col = gid.x * 256u + uint(tid);
    if (row >= p.rows || col >= p.hidden) return;
    ulong idx = ulong(tokens[row]) * ulong(p.hidden) + ulong(col);
    float v;
    if (p.embed_dtype == 2u) {
        v = ((const device float*)embed_raw)[idx];
    } else if (p.embed_dtype == 1u) {
        v = float(((const device half*)embed_raw)[idx]);
    } else {
        v = float(((const device bfloat*)embed_raw)[idx]);
    }
    out[ulong(row) * ulong(p.hidden) + ulong(col)] = bfloat(v);
}

// FITQ 1.0 int8row embedding lookup: w = (int(u8) - 128) * float(scale[tok]) -> BF16 [rows, hidden]
kernel void ergo_dspark_embed_int8row(
    const device uint* tokens      [[buffer(0)]],
    const device uchar* embed_u8   [[buffer(1)]],
    const device half* embed_sc    [[buffer(2)]],
    device bfloat* out             [[buffer(3)]],
    constant DsparkEmbedParams& p  [[buffer(4)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]]
) {
    uint row = gid.y;
    uint col = gid.x * 256u + uint(tid);
    if (row >= p.rows || col >= p.hidden) return;
    uint tok = tokens[row];
    ulong idx = ulong(tok) * ulong(p.hidden) + ulong(col);
    float v = float(int(embed_u8[idx]) - 128) * float(embed_sc[tok]);
    out[ulong(row) * ulong(p.hidden) + ulong(col)] = bfloat(v);
}

struct DsparkMarkovParams {
    uint vocab;        // active head vocab count (262144 full, or cut e.g. 98304 when pruned)
    uint rank;         // 256
    uint step;         // 0..7 (reads draft_toks[step], writes draft_toks[step+1])
    uint hidden;       // 8192
    uint chunks;       // 256
    uint use_markov;   // 1 = add markov_w2 @ markov_w1[prev], 0 = pure base_logits argmax (diagnostic)
    uint write_logits; // 0 = greedy fast path (no write), 1 = write final BF16 score back to base_logits
    uint tail_start;   // 251264 (ASCII punctuation/symbol block) when pruned, 0 when full
    uint tail_len;     // 448 when pruned, 0 when full
    uint extra_len;    // dynamic rare prompt/output tokens (<= 512)
};

struct DsparkExtraParams {
    uint rows;         // active_slots (<= 8)
    uint n_extra;      // number of rare tokens
    uint hidden;       // 8192 (multiple of 32)
    uint extra_stride; // 512
};

// Dynamic rare-token lm_head gather GEMV: 1 TG (256 thr) per rare token, loads W row ONCE across all <=8 draft rows!
kernel void ergo_dspark_lm_head_extra(
    const device bfloat* H          [[buffer(0)]], // [rows, hidden]
    const device char* w_codes      [[buffer(1)]], // [262144, hidden] Q8_0
    const device half* w_scales     [[buffer(2)]], // [262144, hidden/32]
    const device uint* extra_ids    [[buffer(3)]], // [n_extra]
    device bfloat* out              [[buffer(4)]], // [rows, extra_stride]
    constant DsparkExtraParams& p   [[buffer(5)]],
    uint gid                        [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort sg                       [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]]
) {
    if (gid >= p.n_extra) return;
    uint real_v = extra_ids[gid];
    uint n_g = p.hidden >> 5;
    const device char* wp = w_codes + ulong(real_v) * ulong(p.hidden);
    const device half* ws = w_scales + ulong(real_v) * ulong(n_g);

    float acc[8];
    DSP_UNROLL for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0f;

    for (uint g = uint(tid); g < n_g; g += 256u) {
        float sc = float(ws[g]);
        const device uint4* wp16 = (const device uint4*)(wp + 32u * g);
        uint4 wlo = wp16[0];
        uint4 whi = wp16[1];
        float4 f0 = float4(as_type<char4>(wlo.x));
        float4 f1 = float4(as_type<char4>(wlo.y));
        float4 f2 = float4(as_type<char4>(wlo.z));
        float4 f3 = float4(as_type<char4>(wlo.w));
        float4 f4 = float4(as_type<char4>(whi.x));
        float4 f5 = float4(as_type<char4>(whi.y));
        float4 f6 = float4(as_type<char4>(whi.z));
        float4 f7 = float4(as_type<char4>(whi.w));
        for (uint r = 0u; r < p.rows; ++r) {
            const device uint4* x16 = (const device uint4*)(H + ulong(r) * ulong(p.hidden) + 32u * g);
            uint4 x0 = x16[0], x1 = x16[1], x2 = x16[2], x3 = x16[3];
            float dp = dot(float4(as_type<vec<bfloat, 4>>(x0.xy)), f0)
                     + dot(float4(as_type<vec<bfloat, 4>>(x0.zw)), f1)
                     + dot(float4(as_type<vec<bfloat, 4>>(x1.xy)), f2)
                     + dot(float4(as_type<vec<bfloat, 4>>(x1.zw)), f3)
                     + dot(float4(as_type<vec<bfloat, 4>>(x2.xy)), f4)
                     + dot(float4(as_type<vec<bfloat, 4>>(x2.zw)), f5)
                     + dot(float4(as_type<vec<bfloat, 4>>(x3.xy)), f6)
                     + dot(float4(as_type<vec<bfloat, 4>>(x3.zw)), f7);
            acc[r] = fma(dp, sc, acc[r]);
        }
    }

    threadgroup float sg_sum[8][8];
    for (uint r = 0u; r < p.rows; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0u) sg_sum[r][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(tid) < p.rows) {
        float tot = sg_sum[tid][0] + sg_sum[tid][1] + sg_sum[tid][2] + sg_sum[tid][3]
                  + sg_sum[tid][4] + sg_sum[tid][5] + sg_sum[tid][6] + sg_sum[tid][7];
        out[ulong(tid) * ulong(p.extra_stride) + gid] = bfloat(tot);
    }
}

// Grid: threadgroups(chunks=256, 1, 1) of 256 threads. Each thread checks vocab/(chunks*256)=4 tokens.
inline void dspark_merge_top2(
    thread float& v1, thread uint& i1,
    thread float& v2, thread uint& i2,
    float cv, uint ci
) {
    if (ci == 0xFFFFFFFFu) return;
    if (ci == i1) {
        if (cv > v1) v1 = cv;
        return;
    }
    if (cv > v1 || (cv == v1 && ci < i1)) {
        v2 = v1; i2 = i1;
        v1 = cv; i1 = ci;
    } else if (ci != i2 && (cv > v2 || (cv == v2 && ci < i2))) {
        v2 = cv; i2 = ci;
    } else if (ci == i2 && cv > v2) {
        v2 = cv;
    }
}

kernel void ergo_dspark_markov_stage1(
    device bfloat* base_logits       [[buffer(0)]], // [vocab] for current step
    const device bfloat* markov_w1   [[buffer(1)]], // [vocab, 256]
    const device char* w2_codes      [[buffer(2)]], // [vocab, 256] Q8_0
    const device half* w2_scales     [[buffer(3)]], // [vocab, 8]   Q8_0 (group 32)
    const device uint* draft_toks    [[buffer(4)]], // [8]: reads draft_toks[step]
    device float* chunk_val          [[buffer(5)]], // [chunks]
    device uint* chunk_idx           [[buffer(6)]], // [chunks]
    constant DsparkMarkovParams& p   [[buffer(7)]],
    const device bfloat* tail_logits [[buffer(8)]], // [tail_len] when pruned
    const device bfloat* extra_logits [[buffer(9)]], // [extra_len] when pruned
    const device uint* extra_ids     [[buffer(10)]], // [extra_len] when pruned
    uint gid                         [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_e[256];
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];
    threadgroup float sg_val2[8];
    threadgroup uint  sg_idx2[8];

    uint prev_tok = draft_toks[p.step];
    if (p.use_markov != 0u) {
        tg_e[tid] = float(markov_w1[ulong(prev_tok) * 256ul + uint(tid)]);
    } else {
        tg_e[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_v = p.vocab + p.tail_len + p.extra_len;
    uint per_chunk = (total_v + p.chunks - 1u) / p.chunks;
    uint v0 = gid * per_chunk;
    uint v1 = min(v0 + per_chunk, total_v);

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    float sec_v  = -INFINITY;
    uint  sec_i  = 0xFFFFFFFFu;

    for (uint u = v0 + uint(tid); u < v1; u += 256u) {
        uint v;
        float score;
        if (u < p.vocab) {
            v = u;
            score = float(base_logits[u]);
        } else if (u < p.vocab + p.tail_len) {
            uint ti = u - p.vocab;
            v = p.tail_start + ti;
            score = float(tail_logits[ti]);
        } else {
            uint ei = u - p.vocab - p.tail_len;
            v = extra_ids[ei];
            score = float(extra_logits[ei]);
        }
        if (p.use_markov != 0u) {
            const device uint4* wc = (const device uint4*)(w2_codes + ulong(v) * 256ul);
            const device half*  ws = w2_scales + ulong(v) * 8ul;
            float mb = 0.0f;
            DSP_UNROLL for (uint g = 0u; g < 8u; ++g) {
                uint4 wlo = wc[2u * g + 0u];
                uint4 whi = wc[2u * g + 1u];
                const threadgroup float4* e4 = (const threadgroup float4*)(tg_e + g * 32u);
                float dp = dot(e4[0], float4(as_type<char4>(wlo.x)))
                         + dot(e4[1], float4(as_type<char4>(wlo.y)))
                         + dot(e4[2], float4(as_type<char4>(wlo.z)))
                         + dot(e4[3], float4(as_type<char4>(wlo.w)))
                         + dot(e4[4], float4(as_type<char4>(whi.x)))
                         + dot(e4[5], float4(as_type<char4>(whi.y)))
                         + dot(e4[6], float4(as_type<char4>(whi.z)))
                         + dot(e4[7], float4(as_type<char4>(whi.w)));
                mb = fma(dp, float(ws[g]), mb);
            }
            score += mb;
            if (p.write_logits != 0u && u < p.vocab) {
                bfloat sb = bfloat(score);
                base_logits[u] = sb;
                score = float(sb);
            }
        }
        if (score > best_v || (score == best_v && v < best_i)) {
            if (v != best_i) {
                sec_v = best_v;
                sec_i = best_i;
            }
            best_v = score;
            best_i = v;
        } else if (v != best_i && (score > sec_v || (score == sec_v && v < sec_i))) {
            sec_v = score;
            sec_i = v;
        }
    }

    DSP_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
        float ov1 = simd_shuffle_xor(best_v, off);
        uint  oi1 = simd_shuffle_xor(best_i, off);
        float ov2 = simd_shuffle_xor(sec_v, off);
        uint  oi2 = simd_shuffle_xor(sec_i, off);
        dspark_merge_top2(best_v, best_i, sec_v, sec_i, ov1, oi1);
        dspark_merge_top2(best_v, best_i, sec_v, sec_i, ov2, oi2);
    }
    if (lane == 0u) {
        sg_val[sg] = best_v;
        sg_idx[sg] = best_i;
        sg_val2[sg] = sec_v;
        sg_idx2[sg] = sec_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v1 = (lane < 8u) ? sg_val[lane] : -INFINITY;
        uint  i1 = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
        float v2 = (lane < 8u) ? sg_val2[lane] : -INFINITY;
        uint  i2 = (lane < 8u) ? sg_idx2[lane] : 0xFFFFFFFFu;
        DSP_UNROLL for (ushort off = 4u; off >= 1u; off >>= 1) {
            float ov1 = simd_shuffle_xor(v1, off);
            uint  oi1 = simd_shuffle_xor(i1, off);
            float ov2 = simd_shuffle_xor(v2, off);
            uint  oi2 = simd_shuffle_xor(i2, off);
            dspark_merge_top2(v1, i1, v2, i2, ov1, oi1);
            dspark_merge_top2(v1, i1, v2, i2, ov2, oi2);
        }
        if (lane == 0u) {
            chunk_val[gid] = v1;
            chunk_idx[gid] = i1;
            chunk_val[p.chunks + gid] = v2;
            chunk_idx[p.chunks + gid] = i2;
        }
    }
}

// Grid: threadgroups(1, 1, 1) of 256 threads.
// Finalizes top-1 -> draft_toks[step+1], distinct top-2 -> draft_toks[9+step],
// max_val_out[step] = top1_v, max_val_out[8+step] = top1_v - top2_v (alt_gap),
// AND computes confidence_head sigmoid -> conf_out[step].
kernel void ergo_dspark_markov_stage2_conf(
    const device float* chunk_val    [[buffer(0)]],
    const device uint* chunk_idx     [[buffer(1)]],
    const device bfloat* h_row       [[buffer(2)]], // [hidden=8192]
    const device bfloat* markov_w1   [[buffer(3)]], // [vocab, 256]
    const device float* conf_w       [[buffer(4)]], // [8448] (8192 + 256)
    const device float* conf_b       [[buffer(5)]], // [1]
    device uint* draft_toks          [[buffer(6)]], // [17] ([0..8]=branchA, [9..16]=top2)
    device float* conf_out           [[buffer(7)]], // [8]
    device float* max_val_out        [[buffer(8)]], // [16] ([0..7]=top1_v, [8..15]=alt_gap)
    constant DsparkMarkovParams& p   [[buffer(9)]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];
    threadgroup float sg_val2[8];
    threadgroup uint  sg_idx2[8];
    threadgroup float sg_dot[8];

    // 1. Final top-1 & distinct top-2 across 256 chunks
    float best_v = (uint(tid) < p.chunks) ? chunk_val[tid] : -INFINITY;
    uint  best_i = (uint(tid) < p.chunks) ? chunk_idx[tid] : 0xFFFFFFFFu;
    float sec_v  = (uint(tid) < p.chunks) ? chunk_val[p.chunks + tid] : -INFINITY;
    uint  sec_i  = (uint(tid) < p.chunks) ? chunk_idx[p.chunks + tid] : 0xFFFFFFFFu;
    DSP_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
        float ov1 = simd_shuffle_xor(best_v, off);
        uint  oi1 = simd_shuffle_xor(best_i, off);
        float ov2 = simd_shuffle_xor(sec_v, off);
        uint  oi2 = simd_shuffle_xor(sec_i, off);
        dspark_merge_top2(best_v, best_i, sec_v, sec_i, ov1, oi1);
        dspark_merge_top2(best_v, best_i, sec_v, sec_i, ov2, oi2);
    }
    if (lane == 0u) {
        sg_val[sg] = best_v;
        sg_idx[sg] = best_i;
        sg_val2[sg] = sec_v;
        sg_idx2[sg] = sec_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v1 = (lane < 8u) ? sg_val[lane] : -INFINITY;
        uint  i1 = (lane < 8u) ? sg_idx[lane] : 0xFFFFFFFFu;
        float v2 = (lane < 8u) ? sg_val2[lane] : -INFINITY;
        uint  i2 = (lane < 8u) ? sg_idx2[lane] : 0xFFFFFFFFu;
        DSP_UNROLL for (ushort off = 4u; off >= 1u; off >>= 1) {
            float ov1 = simd_shuffle_xor(v1, off);
            uint  oi1 = simd_shuffle_xor(i1, off);
            float ov2 = simd_shuffle_xor(v2, off);
            uint  oi2 = simd_shuffle_xor(i2, off);
            dspark_merge_top2(v1, i1, v2, i2, ov1, oi1);
            dspark_merge_top2(v1, i1, v2, i2, ov2, oi2);
        }
        if (lane == 0u) {
            draft_toks[p.step + 1u] = i1;
            draft_toks[9u + p.step] = i2;
            max_val_out[p.step] = v1;
            max_val_out[8u + p.step] = (i2 != 0xFFFFFFFFu && isfinite(v2)) ? max(0.0f, v1 - v2) : 100.0f;
        }
    }

    // 2. Confidence head: sigmoid(dot(conf_w[0..8192], h_row) + dot(conf_w[8192..8448], markov_w1[prev_tok]) + conf_b[0])
    uint prev_tok = draft_toks[p.step];
    float acc = 0.0f;
    for (uint c = uint(tid); c < p.hidden; c += 256u) {
        acc = fma(float(h_row[c]), conf_w[c], acc);
    }
    acc = fma(float(markov_w1[ulong(prev_tok) * 256ul + uint(tid)]), conf_w[p.hidden + uint(tid)], acc);
    float s = simd_sum(acc);
    if (lane == 0u) sg_dot[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sg_dot[lane] : 0.0f;
        float tot = simd_sum(t);
        if (lane == 0u) {
            float z = tot + conf_b[0];
            conf_out[p.step] = (z >= 0.0f) ? (1.0f / (1.0f + exp(-z))) : (exp(z) / (1.0f + exp(z)));
        }
    }
}

// ============================================================================
// Single-CB GPU Sparse Sampling (100% parity with sampler.zig SparseDist.build)
// Eliminates 7 extra Metal CBs + waitIdle() + 8x CPU 262K scans on temp > 0!
// ============================================================================
struct DsparkSampleParams {
    uint  vocab;      // 262144
    uint  step;       // 0..7
    uint  top_k;      // 0 = disabled
    uint  max_cands;  // 512
    float temperature;
    float top_p;
    float min_p;
    float rand_u;
};

inline bool dspark_cand_before(float pa, uint ia, float pb, uint ib) {
    return (pa > pb) || (pa == pb && ia < ib);
}

// Grid: threadgroups(64, 1, 1) of 256 threads. Reads 512 KiB base_logits straight from L2 (~15 us).
kernel void ergo_dspark_sparse_collect(
    const device bfloat* logits      [[buffer(0)]], // [vocab]
    const device float* max_val_in   [[buffer(1)]], // max_val_in[p.step]
    device atomic_uint* cand_cnt     [[buffer(2)]], // [1] (pre-zeroed on CPU)
    device uint* cand_ids            [[buffer(3)]], // [max_cands]
    device float* cand_probs         [[buffer(4)]], // [max_cands]
    constant DsparkSampleParams& p   [[buffer(5)]],
    uint gid                         [[threadgroup_position_in_grid]],
    uint grid_size                   [[threadgroups_per_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    float max_v = max_val_in[p.step];
    float temp = p.temperature;
    float inv_t = 1.0f / temp;
    float eff_min_p = max(p.min_p, 1e-5f);
    float cutoff = max_v + temp * log(eff_min_p);

    uint stride = grid_size * 256u;
    for (uint base = gid * 256u; base < p.vocab; base += stride) {
        uint v = base + uint(tid);
        float val = (v < p.vocab) ? float(logits[v]) : -INFINITY;
        bool ok = (v < p.vocab) && (val >= cutoff) && isfinite(val);
        uint ok_u = ok ? 1u : 0u;
        uint sg_cnt = simd_sum(ok_u);
        if (sg_cnt > 0u) {
            uint sg_base = 0u;
            if (lane == 0u) sg_base = atomic_fetch_add_explicit(cand_cnt, sg_cnt, memory_order_relaxed);
            sg_base = simd_broadcast_first(sg_base);
            if (ok) {
                uint pos = sg_base + simd_prefix_exclusive_sum(ok_u);
                if (pos < p.max_cands) {
                    cand_ids[pos] = v;
                    cand_probs[pos] = exp((val - max_v) * inv_t);
                }
            }
        }
    }
}

// Grid: threadgroups(1, 1, 1) of 256 threads (~8 us).
// Sorts surviving candidates, applies top_k / min_p / top_p, samples token -> draft_toks[step+1]
// so step+1 Markov head in the SAME Metal command buffer immediately conditions on it!
kernel void ergo_dspark_sparse_sample(
    device uint* cand_cnt            [[buffer(0)]], // [1]
    device uint* cand_ids            [[buffer(1)]], // [max_cands]
    device float* cand_probs         [[buffer(2)]], // [max_cands]
    device uint* draft_toks          [[buffer(3)]], // [17] (reads/writes draft_toks[p.step+1])
    device float* sampled_q_out      [[buffer(4)]], // [8]
    constant DsparkSampleParams& p   [[buffer(5)]],
    ushort tid                       [[thread_index_in_threadgroup]]
) {
    uint n = cand_cnt[0];
    if (n > p.max_cands) {
        if (tid == 0u) cand_cnt[0] = 0x80000000u | n;
        return;
    }
    if (n == 0u) {
        if (tid == 0u) {
            uint g = draft_toks[p.step + 1u];
            cand_ids[0] = g;
            cand_probs[0] = 1.0f;
            cand_cnt[0] = 1u;
            sampled_q_out[p.step] = 1.0f;
        }
        return;
    }

    threadgroup uint  tg_id[512];
    threadgroup float tg_p[512];
    threadgroup uint  tg_keep;

    uint sort_n = 64u;
    while (sort_n < n && sort_n < 512u) sort_n <<= 1;

    uint i0 = uint(tid);
    uint i1 = uint(tid) + 256u;
    if (i0 < sort_n) {
        tg_id[i0] = (i0 < n) ? cand_ids[i0] : 0xFFFFFFFFu;
        tg_p[i0]  = (i0 < n) ? cand_probs[i0] : -1.0f;
    }
    if (i1 < sort_n) {
        tg_id[i1] = (i1 < n) ? cand_ids[i1] : 0xFFFFFFFFu;
        tg_p[i1]  = (i1 < n) ? cand_probs[i1] : -1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_sn = sort_n >> 1;
    for (uint k = 2u; k <= sort_n; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (uint(tid) < half_sn) {
                uint blk = uint(tid) / j;
                uint off = uint(tid) & (j - 1u);
                uint a = blk * (j << 1) + off;
                uint b = a + j;
                bool dir_desc = ((a & k) == 0u);
                float pa = tg_p[a]; uint ia = tg_id[a];
                float pb = tg_p[b]; uint ib = tg_id[b];
                bool a_first = dspark_cand_before(pa, ia, pb, ib);
                if (dir_desc != a_first) {
                    tg_p[a] = pb; tg_id[a] = ib;
                    tg_p[b] = pa; tg_id[b] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        uint keep_len = n;
        if (p.top_k > 0u && keep_len > p.top_k) keep_len = p.top_k;
        if (p.min_p > 0.0f) {
            uint cut_len = 1u;
            while (cut_len < keep_len && tg_p[cut_len] >= p.min_p) cut_len += 1u;
            keep_len = cut_len;
        }
        float sum = 0.0f;
        for (uint i = 0u; i < keep_len; ++i) sum += tg_p[i];
        if (sum <= 0.0f) {
            keep_len = 1u;
            tg_p[0] = 1.0f;
        } else {
            float inv_sum = 1.0f / sum;
            for (uint i = 0u; i < keep_len; ++i) tg_p[i] *= inv_sum;
            if (p.top_p < 1.0f && p.top_p > 0.0f) {
                float cum = 0.0f;
                uint nuc_len = 0u;
                for (uint i = 0u; i < keep_len; ++i) {
                    cum += tg_p[i];
                    nuc_len += 1u;
                    if (cum >= p.top_p) break;
                }
                keep_len = max(1u, nuc_len);
                float sum2 = 0.0f;
                for (uint i = 0u; i < keep_len; ++i) sum2 += tg_p[i];
                float inv2 = (sum2 > 0.0f) ? (1.0f / sum2) : 1.0f;
                for (uint i = 0u; i < keep_len; ++i) tg_p[i] *= inv2;
            }
        }
        float acc = 0.0f;
        uint pick = keep_len - 1u;
        for (uint i = 0u; i < keep_len; ++i) {
            acc += tg_p[i];
            if (p.rand_u < acc) { pick = i; break; }
        }
        draft_toks[p.step + 1u] = tg_id[pick];
        sampled_q_out[p.step] = tg_p[pick];
        cand_cnt[0] = keep_len;
        tg_keep = keep_len;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kl = tg_keep;
    if (i0 < kl) { cand_ids[i0] = tg_id[i0]; cand_probs[i0] = tg_p[i0]; }
    if (i1 < kl) { cand_ids[i1] = tg_id[i1]; cand_probs[i1] = tg_p[i1]; }
}
