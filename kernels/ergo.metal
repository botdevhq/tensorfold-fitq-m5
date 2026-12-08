// Amazon-FMR/Ergo (ErgoForCausalLM) Native Apple Silicon Metal 3.1+ Kernels.
//
// Matches ERGO_TENSORFOLD_SPEC.md & vLLM#71117 1:1:
//   - FP32 residual stream from tok_embeddings through all 64 layers
//   - rms_norm_eps = 1e-12 across every RMSNorm
//   - Gated spherical residual with numerically stable large-scale branch (s < 1 vs s >= 1)
//   - Per-head QK RMSNorm (BF16-rounded) + interleaved-pair (2i, 2i+1) FP32 RoPE (theta=1e6)
//     for local layers ((l+1)%4 != 0, window=512) and NoPE for global layers ((l+1)%4 == 0)
//   - FP32 sigmoid + router_bias top-8 router with routed_scaling_factor = 2*sqrt(2)
//   - Exact bf16(relu(f32(x))^2) activation for Layer 0 dense FFN and shared experts
//   - Per-expert output RMSNorm (eps=1e-12, BF16-rounded) BEFORE FP32-accumulated top-8 sum
#include <metal_stdlib>
using namespace metal;

#define ERGO_UNROLL _Pragma("clang loop unroll(full)")

// Numerically stable spherical residual gate coefficients:
//   alpha = sigmoid(s)
//   beta  = sqrt(1 - alpha^2)                for s < 1
//         = alpha * sqrt(2*exp(-s) + exp(-2s)) for s >= 1
inline float2 ergo_spherical_coefs(float s) {
    float sig = (s >= 0.0f) ? (1.0f / (1.0f + exp(-s)))
                            : (exp(s) / (1.0f + exp(s)));
    float res_coef;
    if (s < 1.0f) {
        res_coef = sqrt(max(1.0f - sig * sig, 0.0f));
    } else {
        float es = exp(-s);
        res_coef = sig * sqrt(fma(2.0f, es, es * es));
    }
    return float2(sig, res_coef);
}

inline float ergo_tg_sum_256(float partial, threadgroup float* sg_buf, ushort sg, ushort lane) {
    float s = simd_sum(partial);
    if (lane == 0u) sg_buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) sg_buf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sg_buf[0];
}

// ============================================================================
// 1. Token Embedding Lookup (F32/BF16/F16) -> FP32 Residual + Layer-0 RMSNorm -> BF16
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoEmbedParams {
    uint  rows;
    uint  hidden;
    uint  embed_dtype; // 0 = bf16, 1 = f16, 2 = f32
    float eps;         // 1e-12
};

inline float ergo_load_embed(const device uchar* base, ulong idx, uint dtype) {
    if (dtype == 2u) return ((const device float*)base)[idx];
    if (dtype == 1u) return float(((const device half*)base)[idx]);
    return float(((const device bfloat*)base)[idx]);
}

kernel void ergo_embed_norm_f32_bf16(
    const device uint* tokens      [[buffer(0)]],
    const device uchar* embed_w    [[buffer(1)]],
    const device float* norm0_w    [[buffer(2)]],
    device float* residual_out     [[buffer(3)]],
    device bfloat* h_out           [[buffer(4)]],
    constant ErgoEmbedParams& p    [[buffer(5)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint tok = tokens[row];
    uint H = p.hidden;
    ulong tok_base = ulong(tok) * H;
    device float* r_dst = residual_out + ulong(row) * H;
    device bfloat* h_dst = h_out + ulong(row) * H;

    float sq = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float v = ergo_load_embed(embed_w, tok_base + c, p.embed_dtype);
        r_dst[c] = v;
        sq = fma(v, v, sq);
    }
    threadgroup float sg_buf[8];
    float total_sq = ergo_tg_sum_256(sq, sg_buf, sg, lane);
    float inv_rms = rsqrt(total_sq / float(H) + p.eps);

    for (uint c = uint(tid); c < H; c += 256u) {
        h_dst[c] = bfloat(r_dst[c] * inv_rms * norm0_w[c]);
    }
}

// ============================================================================
// 2. Exact Fused Sublayer Boundary: ergo_residual_norm_f32_bf16
//    1. Optional shared expert RMSNorm (eps=1e-12, BF16) + BF16 add to branch
//    2. post_norm (FP32 RMSNorm, eps=1e-12)
//    3. Gated spherical residual -> FP32 residual_out (in-place)
//    4. Optional next_norm (FP32 RMSNorm, eps=1e-12) -> BF16 next_input
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoResidualNormParams {
    uint  rows;
    uint  hidden;
    uint  has_shared;    // 1 on MoE FFN boundary, 0 on Attention / L0 dense boundary
    uint  has_next_norm; // 1 to write bf16 next_input
    float eps;           // 1e-12
    uint  pad0;
};

kernel void ergo_residual_norm_f32_bf16(
    const device bfloat* branch       [[buffer(0)]],
    const device bfloat* shared       [[buffer(1)]],
    const device float* shared_scale  [[buffer(2)]],
    const device float* post_w        [[buffer(3)]],
    const device float* res_scale     [[buffer(4)]],
    const device float* next_w        [[buffer(5)]],
    device float* residual            [[buffer(6)]],
    device bfloat* next_input         [[buffer(7)]],
    constant ErgoResidualNormParams& p [[buffer(8)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort tid                        [[thread_index_in_threadgroup]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;
    ulong row_off = ulong(row) * H;

    const device bfloat* br = branch + row_off;
    const device bfloat* sh = shared + row_off;
    device float* res = residual + row_off;
    device bfloat* nxt = next_input + row_off;

    threadgroup float sg_buf[8];

    // Step 1: Optional shared expert RMSNorm -> BF16 round -> BF16 add with branch
    float inv_s = 0.0f;
    if (p.has_shared != 0u) {
        float sq_s = 0.0f;
        for (uint c = uint(tid); c < H; c += 256u) {
            float sv = float(sh[c]);
            sq_s = fma(sv, sv, sq_s);
        }
        float tot_s = ergo_tg_sum_256(sq_s, sg_buf, sg, lane);
        inv_s = rsqrt(tot_s / float(H) + p.eps);
    }

    // Step 2: Sum of squares for post_norm on (combined) BF16 branch
    float sq_b = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float b_val = float(br[c]);
        if (p.has_shared != 0u) {
            bfloat s_norm = bfloat(float(sh[c]) * inv_s * shared_scale[c]);
            bfloat b_comb = bfloat(b_val + float(s_norm));
            b_val = float(b_comb);
        }
        sq_b = fma(b_val, b_val, sq_b);
    }
    float tot_b = ergo_tg_sum_256(sq_b, sg_buf, sg, lane);
    float inv_b = rsqrt(tot_b / float(H) + p.eps);

    // Step 3: post_norm -> gated spherical residual -> FP32 residual_out + sq for next_norm
    float sq_r = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float b_val = float(br[c]);
        if (p.has_shared != 0u) {
            bfloat s_norm = bfloat(float(sh[c]) * inv_s * shared_scale[c]);
            bfloat b_comb = bfloat(b_val + float(s_norm));
            b_val = float(b_comb);
        }
        float b_norm = b_val * inv_b * post_w[c];
        float2 coefs = ergo_spherical_coefs(res_scale[c]);
        float r_new = fma(coefs.x, b_norm, coefs.y * res[c]);
        res[c] = r_new;
        sq_r = fma(r_new, r_new, sq_r);
    }

    // Step 4: Optional next_norm -> BF16 next_input
    if (p.has_next_norm != 0u) {
        float tot_r = ergo_tg_sum_256(sq_r, sg_buf, sg, lane);
        float inv_r = rsqrt(tot_r / float(H) + p.eps);
        for (uint c = uint(tid); c < H; c += 256u) {
            nxt[c] = bfloat(res[c] * inv_r * next_w[c]);
        }
    }
}

// ============================================================================
// 3. Per-Head QK RMSNorm (eps=1e-12, BF16-rounded) + Interleaved-Pair (2i, 2i+1)
//    FP32 RoPE (theta=1e6) for local layers, or NoPE for global layers.
//    Supports ring-buffer KV slots (pos % 512) for local layers and linear slots for global!
//    Grid: threadgroups(num_heads + num_kv_heads, rows, 1) of 32 threads (1 simdgroup/head).
// ============================================================================
struct ErgoQkRopeParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  head_dim;
    uint  qkv_stride;
    uint  use_rope;      // 1 for local layers ((l+1)%4 != 0), 0 for global NoPE layers
    uint  ring_size;     // 512 for local sliding-window ring buffer, 0 for linear global cache
    float eps;           // 1e-12
};

kernel void ergo_qk_norm_interleaved_rope(
    const device bfloat* qkv_buf   [[buffer(0)]],
    const device float* q_norm     [[buffer(1)]],
    const device float* k_norm     [[buffer(2)]],
    const device float* inv_freq   [[buffer(3)]],
    const device uint* positions   [[buffer(4)]],
    const device uint* kv_slots    [[buffer(5)]],
    device bfloat* q_out           [[buffer(6)]],
    device bfloat* k_cache         [[buffer(7)]],
    device bfloat* v_cache         [[buffer(8)]],
    constant ErgoQkRopeParams& p   [[buffer(9)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.rows || idx >= (p.num_heads + p.num_kv_heads)) return;

    uint hd = p.head_dim;
    uint half_hd = hd >> 1;
    float pos = float(positions[row]);
    const device bfloat* row_ptr = qkv_buf + ulong(row) * p.qkv_stride;

    if (idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * hd;
        device bfloat* dst = q_out + (ulong(row) * p.num_heads + idx) * hd;

        float sq = 0.0f;
        for (uint i = uint(lane); i < half_hd; i += 32u) {
            float a = float(src[2u * i]);
            float b = float(src[2u * i + 1u]);
            sq = fma(a, a, fma(b, b, sq));
        }
        float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);

        for (uint i = uint(lane); i < half_hd; i += 32u) {
            // BF16-rounded QK RMSNorm before optional interleaved FP32 RoPE
            float a = float(bfloat(float(src[2u * i])      * inv * q_norm[2u * i]));
            float b = float(bfloat(float(src[2u * i + 1u]) * inv * q_norm[2u * i + 1u]));
            if (p.use_rope != 0u) {
                float angle = pos * inv_freq[i];
                float c = cos(angle);
                float s = sin(angle);
                float ra = a * c - b * s;
                float rb = a * s + b * c;
                a = ra;
                b = rb;
            }
            dst[2u * i]      = bfloat(a);
            dst[2u * i + 1u] = bfloat(b);
        }
        return;
    }

    uint kh = idx - p.num_heads;
    uint raw_slot = kv_slots[row];
    uint slot = (p.ring_size != 0u) ? (raw_slot % p.ring_size) : raw_slot;

    ulong k_off = ulong(p.num_heads + kh) * hd;
    ulong v_off = ulong(p.num_heads + p.num_kv_heads + kh) * hd;
    const device bfloat* k_src = row_ptr + k_off;
    const device bfloat* v_src = row_ptr + v_off;

    ulong cache_base = (ulong(slot) * p.num_kv_heads + kh) * hd;
    device bfloat* k_dst = k_cache + cache_base;
    device bfloat* v_dst = v_cache + cache_base;

    float sq = 0.0f;
    for (uint i = uint(lane); i < half_hd; i += 32u) {
        float a = float(k_src[2u * i]);
        float b = float(k_src[2u * i + 1u]);
        sq = fma(a, a, fma(b, b, sq));
    }
    float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);

    for (uint i = uint(lane); i < half_hd; i += 32u) {
        float a = float(bfloat(float(k_src[2u * i])      * inv * k_norm[2u * i]));
        float b = float(bfloat(float(k_src[2u * i + 1u]) * inv * k_norm[2u * i + 1u]));
        if (p.use_rope != 0u) {
            float angle = pos * inv_freq[i];
            float c = cos(angle);
            float s = sin(angle);
            float ra = a * c - b * s;
            float rb = a * s + b * c;
            a = ra;
            b = rb;
        }
        k_dst[2u * i]      = bfloat(a);
        k_dst[2u * i + 1u] = bfloat(b);
        v_dst[2u * i]      = v_src[2u * i];
        v_dst[2u * i + 1u] = v_src[2u * i + 1u];
    }
}

// ============================================================================
// 4. Ergo Hybrid Local (512-tok Ring Buffer) / Global Causal Flash GQA (HD=128)
//    Grid: threadgroups(num_heads, rows, 1) of 128 threads (4 simdgroups).
// ============================================================================
struct ErgoAttnParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;      // 512 for local ring buffer, 0 for linear global cache
    uint  sliding_window; // 512 for local layers, 0 for global full causal
    float scale;          // 1/sqrt(128) (* global_attention_scale for global)
};

kernel void ergo_flash_attn(
    const device bfloat* q_in    [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device uint* seq_lens  [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    constant ErgoAttnParams& p   [[buffer(5)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    uint head = grp.x;
    uint row = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;

    uint kv_head = head / (p.num_heads / p.num_kv_heads);
    const device bfloat* q_ptr = q_in + (ulong(row) * p.num_heads + head) * H128;

    float q0 = float(q_ptr[lane]) * p.scale;
    float q1 = float(q_ptr[32u + lane]) * p.scale;
    float q2 = float(q_ptr[64u + lane]) * p.scale;
    float q3 = float(q_ptr[96u + lane]) * p.scale;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    ulong kv_stride = ulong(p.num_kv_heads) * H128;
    ulong kh_off = ulong(kv_head) * H128;
    uint total_seq = seq_lens[row];
    uint sw_start = (p.sliding_window != 0u && total_seq > p.sliding_window)
        ? (total_seq - p.sliding_window) : 0u;
    uint t_first = uint(sg);
    if (t_first < sw_start) t_first += ((sw_start - t_first + 3u) & ~3u);

    for (uint t = t_first; t < total_seq; t += 4u) {
        uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
        const device bfloat* kp = k_cache + ulong(slot) * kv_stride + kh_off;
        float dot_part = fma(q0, float(kp[lane]),
                         fma(q1, float(kp[32u + lane]),
                         fma(q2, float(kp[64u + lane]),
                             q3 * float(kp[96u + lane]))));
        float score = simd_sum(dot_part);
        float new_m = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        float prob = exp(score - new_m);
        l_val = fma(l_val, alpha, prob);
        m_val = new_m;

        const device bfloat* vp = v_cache + ulong(slot) * kv_stride + kh_off;
        a0 = fma(a0, alpha, prob * float(vp[lane]));
        a1 = fma(a1, alpha, prob * float(vp[32u + lane]));
        a2 = fma(a2, alpha, prob * float(vp[64u + lane]));
        a3 = fma(a3, alpha, prob * float(vp[96u + lane]));
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4][H128];

    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    tg_acc[sg][lane]       = a0;
    tg_acc[sg][32u + lane] = a1;
    tg_acc[sg][64u + lane] = a2;
    tg_acc[sg][96u + lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    float w[4];
    float gl = 0.0f;
    ERGO_UNROLL for (uint s = 0u; s < 4u; ++s) {
        w[s] = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
        gl += tg_l[s] * w[s];
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    device bfloat* out_ptr = out + (ulong(row) * p.num_heads + head) * H128;
    ERGO_UNROLL for (uint q = 0u; q < 4u; ++q) {
        uint idx = q * 32u + uint(lane);
        float o = 0.0f;
        ERGO_UNROLL for (uint s = 0u; s < 4u; ++s) {
            o = fma(tg_acc[s][idx], w[s], o);
        }
        out_ptr[idx] = bfloat(o * inv_l);
    }
}

// ============================================================================
// 5. Fused Ergo Sigmoid + Router-Bias Top-K Router
//    Computes FP32 logits from gate_kernel_T [E, H] (transposed on load),
//    probs = sigmoid(logits), sel_scores = probs + router_bias, top_k selection,
//    and renormalization * routed_scaling_factor (2.8284271247461903 = 2*sqrt(2)).
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoRouterParams {
    uint  rows;
    uint  hidden;
    uint  n_experts;             // <= ERGO_MAX_ROUTER_EXPERTS (256 for Ergo)
    uint  top_k;                 // <= ERGO_MAX_ROUTER_TOPK (8 for Ergo)
    uint  has_bias;              // 1 for Ergo router_bias
    float routed_scaling_factor; // 2.8284271247461903
};

kernel void ergo_sigmoid_topk_router(
    const device bfloat* X              [[buffer(0)]],
    const device bfloat* gate_kernel_T  [[buffer(1)]],
    const device float* router_bias     [[buffer(2)]],
    device uint* out_ids                [[buffer(3)]],
    device float* out_weights           [[buffer(4)]],
    constant ErgoRouterParams& p        [[buffer(5)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;

    threadgroup float probs_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float score_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    const device bfloat* x_row = X + ulong(row) * p.hidden;
    uint k4 = p.hidden >> 2;
    const device vec<bfloat, 4>* x4 = (const device vec<bfloat, 4>*)x_row;

    // 1. FP32 logits = X[row] @ gate_kernel_T^T -> sigmoid + bias
    for (uint e = uint(sg); e < p.n_experts; e += 8u) {
        const device vec<bfloat, 4>* w4 = (const device vec<bfloat, 4>*)(gate_kernel_T + ulong(e) * p.hidden);
        float4 acc = float4(0.0f);
        for (uint i = uint(lane); i < k4; i += 32u) {
            acc = fma(float4(x4[i]), float4(w4[i]), acc);
        }
        float logit = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (lane == 0u) {
            float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                         : (exp(logit) / (1.0f + exp(logit)));
            probs_s[e] = prob;
            score_s[e] = (p.has_bias != 0u) ? (prob + router_bias[e]) : prob;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact deterministic top-k selection by sel_scores (tie-break: lower expert id)
    threadgroup uint  sel_idx[ERGO_MAX_ROUTER_TOPK];
    threadgroup float sel_prob[ERGO_MAX_ROUTER_TOPK];

    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = uint(tid); e < p.n_experts; e += 256u) {
            float v = score_s[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        // Simdgroup argmax reduction
        ERGO_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_v[sg] = best_v;
            sg_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = sg_v[0];
            uint  gi = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
                    gv = sg_v[s];
                    gi = sg_i[s];
                }
            }
            sel_idx[k]  = gi;
            sel_prob[k] = probs_s[gi];
            score_s[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Renormalize selected probabilities & apply routed_scaling_factor (2*sqrt(2))
    if (tid == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) denom += sel_prob[k];
        float scale = (denom > 0.0f) ? (p.routed_scaling_factor / denom) : 0.0f;
        device uint*  id_dst = out_ids     + ulong(row) * p.top_k;
        device float* w_dst  = out_weights + ulong(row) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            id_dst[k] = sel_idx[k];
            w_dst[k]  = sel_prob[k] * scale;
        }
    }
}

// ============================================================================
// 6. Exact ReLU^2 Activation: bf16(relu(f32(x))^2) (Layer 0 dense & shared expert)
//    Grid: threads(count, 1, 1) of 256 threads. Supports in-place (in == out).
// ============================================================================
kernel void ergo_relu2_bf16(
    const device bfloat* in  [[buffer(0)]],
    device bfloat* out       [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    float v = float(in[tid]);
    float r = max(v, 0.0f);
    out[tid] = bfloat(r * r);
}

// ============================================================================
// 7. Standalone Per-Expert Output RMSNorm (eps=1e-12, BF16-rounded) + Weighted Sum
//    - ergo_expert_rmsnorm_weighted_sum     : for BF16 expert outputs [rows, top_k, H]
//    - ergo_expert_rmsnorm_weighted_sum_f32 : for FP32 expert outputs [rows, top_k, H]
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoExpertCombineParams {
    uint  rows;
    uint  hidden;
    uint  top_k;   // <= ERGO_MAX_ROUTER_TOPK (8 for Ergo)
    float eps;     // 1e-12
};

kernel void ergo_expert_rmsnorm_weighted_sum(
    const device bfloat* expert_out        [[buffer(0)]],
    const device uint* expert_inds         [[buffer(1)]],
    const device float* expert_weights     [[buffer(2)]],
    const device bfloat* expert_norm_scale [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant ErgoExpertCombineParams& p    [[buffer(5)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;

    threadgroup float tg_inv_rms[ERGO_MAX_ROUTER_TOPK];
    threadgroup uint  tg_eids[ERGO_MAX_ROUTER_TOPK];
    threadgroup float tg_w[ERGO_MAX_ROUTER_TOPK];

    // Each simdgroup computes inv_rms for expert slots sg, sg+8, ... in parallel!
    for (uint k = uint(sg); k < p.top_k; k += 8u) {
        const device bfloat* yk = expert_out + (ulong(row) * p.top_k + k) * H;
        float sq = 0.0f;
        for (uint c = uint(lane); c < H; c += 32u) {
            float v = float(yk[c]);
            sq = fma(v, v, sq);
        }
        float tot = simd_sum(sq);
        if (lane == 0u) {
            tg_inv_rms[k] = rsqrt(tot / float(H) + p.eps);
            tg_eids[k]    = expert_inds[ulong(row) * p.top_k + k];
            tg_w[k]       = expert_weights[ulong(row) * p.top_k + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = out + ulong(row) * H;
    for (uint c = uint(tid); c < H; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = tg_eids[k];
            float yv = float(expert_out[(ulong(row) * p.top_k + k) * H + c]);
            bfloat y_norm = bfloat(yv * tg_inv_rms[k] * float(expert_norm_scale[ulong(e) * H + c]));
            acc = fma(tg_w[k], float(y_norm), acc);
        }
        dst[c] = bfloat(acc);
    }
}

kernel void ergo_expert_rmsnorm_weighted_sum_f32(
    const device float* expert_out         [[buffer(0)]],
    const device uint* expert_inds         [[buffer(1)]],
    const device float* expert_weights     [[buffer(2)]],
    const device bfloat* expert_norm_scale [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant ErgoExpertCombineParams& p    [[buffer(5)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;

    threadgroup float tg_inv_rms[ERGO_MAX_ROUTER_TOPK];
    threadgroup uint  tg_eids[ERGO_MAX_ROUTER_TOPK];
    threadgroup float tg_w[ERGO_MAX_ROUTER_TOPK];

    for (uint k = uint(sg); k < p.top_k; k += 8u) {
        const device float* yk = expert_out + (ulong(row) * p.top_k + k) * H;
        float sq = 0.0f;
        for (uint c = uint(lane); c < H; c += 32u) {
            float v = yk[c];
            sq = fma(v, v, sq);
        }
        float tot = simd_sum(sq);
        if (lane == 0u) {
            tg_inv_rms[k] = rsqrt(tot / float(H) + p.eps);
            tg_eids[k]    = expert_inds[ulong(row) * p.top_k + k];
            tg_w[k]       = expert_weights[ulong(row) * p.top_k + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = out + ulong(row) * H;
    for (uint c = uint(tid); c < H; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = tg_eids[k];
            float yv = expert_out[(ulong(row) * p.top_k + k) * H + c];
            bfloat y_norm = bfloat(yv * tg_inv_rms[k] * float(expert_norm_scale[ulong(e) * H + c]));
            acc = fma(tg_w[k], float(y_norm), acc);
        }
        dst[c] = bfloat(acc);
    }
}

// ============================================================================
// 8. FP32 Residual -> BF16 Aux Hidden State Capture (for Ergo-dspark drafter)
// ============================================================================
kernel void ergo_f32_to_bf16(
    const device float* in   [[buffer(0)]],
    device bfloat* out       [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    out[tid] = bfloat(in[tid]);
}


// ============================================================================
// 9. Packed In-Memory Q8_0 (group-32 int8 + f16 scale) Dense/Shared/LM-Head Kernels
//    - ergo_q8_mv1_bf16 / ergo_q8_mv1_relu2 : rows=1, 16 lanes/row (1024 TGs @ N=8192), 128-bit uint4 loads
//    - ergo_q8_mv_bf16  / ergo_q8_mv_relu2  : rows=2..8, 8 lanes/row, register-tiled weight reuse
//    - ergo_q8_mma_bf16 / ergo_q8_mma_relu2 : fallback simdgroup_bfloat8x8 (32x64) when Metal 4 NAX unavailable
// ============================================================================
struct ErgoQ8Params {
    uint rows;
    uint n;
    uint k;
    uint add_res;
};

inline float ergo_xtree8(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v;
}

inline float ergo_xtree16(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 8);
    return v;
}

template <uint MODE>
inline void ergo_q8_mv1_impl(
    const device bfloat* X,
    const device char* Wp,
    const device half* Ws,
    device bfloat* Y,
    constant ErgoQ8Params& a,
    uint tg_x,
    ushort sg,
    ushort lane
) {
    // 4 simdgroups x 2 rows/sg = 8 rows per threadgroup; 16 lanes per row -> 512B coalesced reads!
    const uint n = (tg_x * 4u + uint(sg)) * 2u + (uint(lane) >> 4);
    const uint c = uint(lane) & 15u;
    if (n >= a.n) return;
    const uint groups = a.k >> 5;
    const device char* wp = Wp + ulong(n) * a.k;
    const device half* ws = Ws + ulong(n) * groups;

    float acc = 0.0f;
    for (uint g = c; g < groups; g += 16u) {
        const float sc = float(ws[g]);
        const device uint4* wp16 = (const device uint4*)(wp + 32u * g);
        const uint4 wlo = wp16[0];
        const uint4 whi = wp16[1];
        const device uint4* x16 = (const device uint4*)(X + 32u * g);
        const uint4 x0 = x16[0];
        const uint4 x1 = x16[1];
        const uint4 x2 = x16[2];
        const uint4 x3 = x16[3];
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
    const float s = ergo_xtree16(acc);
    if (c == 0u) {
        if (MODE == 1u) {
            const float v = max(float(bfloat(s)), 0.0f);
            Y[n] = bfloat(v * v);
        } else {
            Y[n] = (a.add_res != 0u) ? bfloat(float(Y[n]) + s) : bfloat(s);
        }
    }
}

kernel void ergo_q8_mv1_bf16(
    const device bfloat* X [[buffer(0)]],
    const device char* Wp  [[buffer(1)]],
    const device half* Ws  [[buffer(2)]],
    device bfloat* Y       [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint tg_x              [[threadgroup_position_in_grid]],
    ushort sg              [[simdgroup_index_in_threadgroup]],
    ushort lane            [[thread_index_in_simdgroup]]
) {
    ergo_q8_mv1_impl<0u>(X, Wp, Ws, Y, a, tg_x, sg, lane);
}

kernel void ergo_q8_mv1_relu2(
    const device bfloat* X [[buffer(0)]],
    const device char* Wp  [[buffer(1)]],
    const device half* Ws  [[buffer(2)]],
    device bfloat* Y       [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint tg_x              [[threadgroup_position_in_grid]],
    ushort sg              [[simdgroup_index_in_threadgroup]],
    ushort lane            [[thread_index_in_simdgroup]]
) {
    ergo_q8_mv1_impl<1u>(X, Wp, Ws, Y, a, tg_x, sg, lane);
}

template <uint MODE>
inline void ergo_q8_mv_impl(
    const device bfloat* X,
    const device char* Wp,
    const device half* Ws,
    device bfloat* Y,
    constant ErgoQ8Params& a,
    uint tg_x,
    ushort sg,
    ushort lane
) {
    const uint n = (tg_x * 4u + uint(sg)) * 4u + (uint(lane) >> 3);
    const uint c = uint(lane) & 7u;
    if (n >= a.n) return;
    const uint groups = a.k >> 5;
    const device char* wp = Wp + ulong(n) * a.k;
    const device half* ws = Ws + ulong(n) * groups;

    for (uint r0 = 0u; r0 < a.rows; r0 += 8u) {
        const uint rn = min(8u, a.rows - r0);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint g = c; g < groups; g += 8u) {
            const float sc = float(ws[g]);
            const device uint4* wp16 = (const device uint4*)(wp + 32u * g);
            const uint4 wlo = wp16[0];
            const uint4 whi = wp16[1];
            const float4 w0 = float4(as_type<char4>(wlo.x));
            const float4 w1 = float4(as_type<char4>(wlo.y));
            const float4 w2 = float4(as_type<char4>(wlo.z));
            const float4 w3 = float4(as_type<char4>(wlo.w));
            const float4 w4 = float4(as_type<char4>(whi.x));
            const float4 w5 = float4(as_type<char4>(whi.y));
            const float4 w6 = float4(as_type<char4>(whi.z));
            const float4 w7 = float4(as_type<char4>(whi.w));
            for (uint r = 0u; r < rn; ++r) {
                const device uint4* x16 = (const device uint4*)(X + ulong(r0 + r) * a.k + 32u * g);
                const uint4 x0 = x16[0];
                const uint4 x1 = x16[1];
                const uint4 x2 = x16[2];
                const uint4 x3 = x16[3];
                float p = dot(float4(as_type<vec<bfloat, 4>>(x0.xy)), w0)
                        + dot(float4(as_type<vec<bfloat, 4>>(x0.zw)), w1)
                        + dot(float4(as_type<vec<bfloat, 4>>(x1.xy)), w2)
                        + dot(float4(as_type<vec<bfloat, 4>>(x1.zw)), w3)
                        + dot(float4(as_type<vec<bfloat, 4>>(x2.xy)), w4)
                        + dot(float4(as_type<vec<bfloat, 4>>(x2.zw)), w5)
                        + dot(float4(as_type<vec<bfloat, 4>>(x3.xy)), w6)
                        + dot(float4(as_type<vec<bfloat, 4>>(x3.zw)), w7);
                acc[r] = fma(p, sc, acc[r]);
            }
        }
        for (uint r = 0u; r < rn; ++r) {
            const float s = ergo_xtree8(acc[r]);
            if (c == 0u) {
                const ulong at = ulong(r0 + r) * a.n + n;
                if (MODE == 1u) {
                    const float v = max(float(bfloat(s)), 0.0f);
                    Y[at] = bfloat(v * v);
                } else {
                    Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + s) : bfloat(s);
                }
            }
        }
    }
}

kernel void ergo_q8_mv_bf16(
    const device bfloat* X [[buffer(0)]],
    const device char* Wp  [[buffer(1)]],
    const device half* Ws  [[buffer(2)]],
    device bfloat* Y       [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint tg_x              [[threadgroup_position_in_grid]],
    ushort sg              [[simdgroup_index_in_threadgroup]],
    ushort lane            [[thread_index_in_simdgroup]]
) {
    ergo_q8_mv_impl<0u>(X, Wp, Ws, Y, a, tg_x, sg, lane);
}

kernel void ergo_q8_mv_relu2(
    const device bfloat* X [[buffer(0)]],
    const device char* Wp  [[buffer(1)]],
    const device half* Ws  [[buffer(2)]],
    device bfloat* Y       [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint tg_x              [[threadgroup_position_in_grid]],
    ushort sg              [[simdgroup_index_in_threadgroup]],
    ushort lane            [[thread_index_in_simdgroup]]
) {
    ergo_q8_mv_impl<1u>(X, Wp, Ws, Y, a, tg_x, sg, lane);
}

union ErgoQ8MmaSm {
    struct {
        bfloat xs[32u * 40u];
        bfloat ws[64u * 40u];
    } ab;
    float ys[32u * 64u];
};

template <uint MODE>
inline void ergo_q8_mma_impl(
    const device bfloat* X,
    const device char* Wp,
    const device half* Ws,
    device bfloat* Y,
    constant ErgoQ8Params& a,
    threadgroup ErgoQ8MmaSm& sm,
    uint2 tg,
    ushort tid,
    ushort sg
) {
    constexpr uint BK = 32u, LD = 40u;
    const uint r0 = tg.y * 32u, n0 = tg.x * 64u;
    const uint sn = uint(sg) >> 1, sr = uint(sg) & 1u;
    const uint groups = a.k >> 5;
    const uint ln = uint(tid) >> 1;
    const uint hc = (uint(tid) & 1u) * 16u;
    const uint gn_w = n0 + ln;

    simdgroup_float8x8 acc[2][4];
    ERGO_UNROLL for (uint i = 0u; i < 2u; ++i)
        ERGO_UNROLL for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0u; k0 < a.k; k0 += BK) {
        {
            const uint lr = uint(tid) >> 2, lc = (uint(tid) & 3u) * 8u;
            const uint gr = r0 + lr;
            if (gr < a.rows && k0 + lc < a.k) {
                *(threadgroup uint4*)(sm.ab.xs + lr * LD + lc) = *(const device uint4*)(X + ulong(gr) * a.k + k0 + lc);
            } else {
                *(threadgroup uint4*)(sm.ab.xs + lr * LD + lc) = uint4(0u);
            }
        }
        threadgroup vec<bfloat, 4>* dst = (threadgroup vec<bfloat, 4>*)(sm.ab.ws + ln * LD + hc);
        if (gn_w < a.n && k0 + hc < a.k) {
            const float sc = float(Ws[ulong(gn_w) * groups + (k0 >> 5)]);
            const uint4 wv = *(const device uint4*)(Wp + ulong(gn_w) * a.k + k0 + hc);
            dst[0] = vec<bfloat, 4>(float4(as_type<char4>(wv.x)) * sc);
            dst[1] = vec<bfloat, 4>(float4(as_type<char4>(wv.y)) * sc);
            dst[2] = vec<bfloat, 4>(float4(as_type<char4>(wv.z)) * sc);
            dst[3] = vec<bfloat, 4>(float4(as_type<char4>(wv.w)) * sc);
        } else {
            const vec<bfloat, 4> z = vec<bfloat, 4>(bfloat(0.0f));
            dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ERGO_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 xa[2], wb[4];
            ERGO_UNROLL for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(xa[i], sm.ab.xs + (sr * 16u + i * 8u) * LD + kk, LD);
            ERGO_UNROLL for (uint j = 0u; j < 4u; ++j)
                simdgroup_load(wb[j], sm.ab.ws + (sn * 32u + j * 8u) * LD + kk, LD, ulong2(0, 0), true);
            ERGO_UNROLL for (uint i = 0u; i < 2u; ++i)
                ERGO_UNROLL for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], xa[i], wb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ERGO_UNROLL for (uint i = 0u; i < 2u; ++i)
        ERGO_UNROLL for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], sm.ys + (sr * 16u + i * 8u) * 64u + (sn * 32u + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = uint(tid); idx < 32u * 64u; idx += 128u) {
        const uint lr = idx >> 6, ln_o = idx & 63u;
        const uint gr = r0 + lr, gn = n0 + ln_o;
        if (gr < a.rows && gn < a.n) {
            const float s = sm.ys[idx];
            const ulong at = ulong(gr) * a.n + gn;
            if (MODE == 1u) {
                const float v = max(float(bfloat(s)), 0.0f);
                Y[at] = bfloat(v * v);
            } else {
                Y[at] = (a.add_res != 0u) ? bfloat(float(Y[at]) + s) : bfloat(s);
            }
        }
    }
}

kernel void ergo_q8_mma_bf16(
    const device bfloat* X [[buffer(0)]],
    const device char* Wp  [[buffer(1)]],
    const device half* Ws  [[buffer(2)]],
    device bfloat* Y       [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint2 tg               [[threadgroup_position_in_grid]],
    ushort tid             [[thread_index_in_threadgroup]],
    ushort sg              [[simdgroup_index_in_threadgroup]]
) {
    threadgroup ErgoQ8MmaSm sm;
    ergo_q8_mma_impl<0u>(X, Wp, Ws, Y, a, sm, tg, tid, sg);
}

kernel void ergo_q8_mma_relu2(
    const device bfloat* X [[buffer(0)]],
    const device char* Wp  [[buffer(1)]],
    const device half* Ws  [[buffer(2)]],
    device bfloat* Y       [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]],
    uint2 tg               [[threadgroup_position_in_grid]],
    ushort tid             [[thread_index_in_threadgroup]],
    ushort sg              [[simdgroup_index_in_threadgroup]]
) {
    threadgroup ErgoQ8MmaSm sm;
    ergo_q8_mma_impl<1u>(X, Wp, Ws, Y, a, sm, tg, tid, sg);
}


// ============================================================================
// 10. High-Occupancy Parallel Ergo Router (Stage 1: 32 TGs x 8 SGs = 256 experts in parallel;
//     Stage 2: 1 TG exact deterministic top-k + scaling 2*sqrt(2))
// ============================================================================
kernel void ergo_router_logits(
    const device bfloat* X             [[buffer(0)]],
    const device bfloat* gate_kernel_T [[buffer(1)]],
    const device float* router_bias    [[buffer(2)]],
    device float* out_probs            [[buffer(3)]],
    device float* out_scores           [[buffer(4)]],
    constant ErgoRouterParams& p       [[buffer(5)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    uint e = gid.x * 8u + uint(sg);
    if (row >= p.rows || e >= p.n_experts) return;

    const device uint4* x8 = (const device uint4*)(X + ulong(row) * p.hidden);
    const device uint4* w8 = (const device uint4*)(gate_kernel_T + ulong(e) * p.hidden);
    uint k8 = p.hidden >> 3;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    for (uint i = uint(lane); i < k8; i += 32u) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        acc0 = fma(float4(as_type<vec<bfloat, 4>>(xv.xy)), float4(as_type<vec<bfloat, 4>>(wv.xy)), acc0);
        acc1 = fma(float4(as_type<vec<bfloat, 4>>(xv.zw)), float4(as_type<vec<bfloat, 4>>(wv.zw)), acc1);
    }
    float4 tot4 = acc0 + acc1;
    float logit = simd_sum((tot4.x + tot4.y) + (tot4.z + tot4.w));
    if (lane == 0u) {
        float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                     : (exp(logit) / (1.0f + exp(logit)));
        ulong idx = ulong(row) * p.n_experts + e;
        out_probs[idx] = prob;
        out_scores[idx] = (p.has_bias != 0u) ? (prob + router_bias[e]) : prob;
    }
}


// High-occupancy 1-TG-per-expert router logits for rows == 1 (256 TGs x 128 thr -> saturates all 80 M5 Ultra cores!)
kernel void ergo_router_logits_1(
    const device bfloat* X             [[buffer(0)]],
    const device bfloat* gate_kernel_T [[buffer(1)]],
    const device float* router_bias    [[buffer(2)]],
    device float* out_probs            [[buffer(3)]],
    device float* out_scores           [[buffer(4)]],
    constant ErgoRouterParams& p       [[buffer(5)]],
    uint gid                           [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint e = gid;
    if (e >= p.n_experts) return;
    const device uint4* x8 = (const device uint4*)X;
    const device uint4* w8 = (const device uint4*)(gate_kernel_T + ulong(e) * p.hidden);
    uint k8 = p.hidden >> 3;
    uint tid = uint(sg) * 32u + uint(lane);
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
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
        float logit = (sg_s[0] + sg_s[1]) + (sg_s[2] + sg_s[3]);
        float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                     : (exp(logit) / (1.0f + exp(logit)));
        out_probs[e] = prob;
        out_scores[e] = (p.has_bias != 0u) ? (prob + router_bias[e]) : prob;
    }
}

// Zero-barrier 1-simdgroup (32-lane) register-resident top-k for n_experts == 256!
kernel void ergo_router_topk_256(
    const device float* in_probs       [[buffer(0)]],
    const device float* in_scores      [[buffer(1)]],
    device uint* out_ids               [[buffer(2)]],
    device float* out_weights          [[buffer(3)]],
    constant ErgoRouterParams& p       [[buffer(4)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    const device float* rp = in_probs  + ulong(row) * 256ul;
    const device float* rs = in_scores + ulong(row) * 256ul;

    float sc[8];
    ERGO_UNROLL for (uint j = 0u; j < 8u; ++j) {
        sc[j] = rs[j * 32u + uint(lane)];
    }

    uint  sel_i[16];
    float sel_p[16];
    float denom = 0.0f;
    uint tk = min(p.top_k, 16u);
    for (uint k = 0u; k < tk; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        ERGO_UNROLL for (uint j = 0u; j < 8u; ++j) {
            uint e = j * 32u + uint(lane);
            float v = sc[j];
            if (v > best_v || (v == best_v && e < best_i)) { best_v = v; best_i = e; }
        }
        ERGO_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        sel_i[k] = best_i;
        if ((best_i & 31u) == uint(lane)) {
            sc[best_i >> 5] = -INFINITY;
        }
        if (lane == 0u) {
            float pr = rp[best_i];
            sel_p[k] = pr;
            denom += pr;
        }
    }
    if (lane == 0u) {
        float scale = (denom > 0.0f) ? (p.routed_scaling_factor / denom) : 0.0f;
        device uint*  id_dst = out_ids     + ulong(row) * p.top_k;
        device float* w_dst  = out_weights + ulong(row) * p.top_k;
        for (uint k = 0u; k < tk; ++k) {
            id_dst[k] = sel_i[k];
            w_dst[k]  = sel_p[k] * scale;
        }
    }
}

kernel void ergo_router_topk(
    const device float* in_probs       [[buffer(0)]],
    const device float* in_scores      [[buffer(1)]],
    device uint* out_ids               [[buffer(2)]],
    device float* out_weights          [[buffer(3)]],
    constant ErgoRouterParams& p       [[buffer(4)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    threadgroup float score_s[512];
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  sel_idx[16];
    threadgroup float sel_prob[16];

    const device float* rp = in_probs  + ulong(row) * p.n_experts;
    const device float* rs = in_scores + ulong(row) * p.n_experts;
    for (uint e = uint(tid); e < p.n_experts; e += 256u) {
        score_s[e] = rs[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = uint(tid); e < p.n_experts; e += 256u) {
            float v = score_s[e];
            if (v > best_v || (v == best_v && e < best_i)) { best_v = v; best_i = e; }
        }
        ERGO_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sg_v[0]; uint gi = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) { gv = sg_v[s]; gi = sg_i[s]; }
            }
            sel_idx[k] = gi;
            sel_prob[k] = rp[gi];
            score_s[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) denom += sel_prob[k];
        float scale = (denom > 0.0f) ? (p.routed_scaling_factor / denom) : 0.0f;
        device uint*  id_dst = out_ids     + ulong(row) * p.top_k;
        device float* w_dst  = out_weights + ulong(row) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            id_dst[k] = sel_idx[k];
            w_dst[k]  = sel_prob[k] * scale;
        }
    }
}

// ============================================================================
// 11. High-Occupancy Parallel Per-Expert RMSNorm + Weighted Sum
//     Stage 1: Grid (top_k, rows, 1) of 256 threads -> inv_rms[rows, top_k]
//     Stage 2: Grid (H / 256, rows, 1) of 256 threads -> out[rows, H]
// ============================================================================
kernel void ergo_expert_inv_rms_f32(
    const device float* expert_out      [[buffer(0)]],
    device float* inv_rms_out           [[buffer(1)]],
    constant ErgoExpertCombineParams& p [[buffer(2)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint k = gid.x, row = gid.y;
    if (row >= p.rows || k >= p.top_k) return;
    uint H = p.hidden;
    const device float4* y4 = (const device float4*)(expert_out + (ulong(row) * p.top_k + k) * H);
    uint h4 = H >> 2;
    float4 sq4 = float4(0.0f);
    for (uint i = uint(tid); i < h4; i += 256u) {
        float4 v = y4[i];
        sq4 = fma(v, v, sq4);
    }
    threadgroup float sg_buf[8];
    float tot = ergo_tg_sum_256((sq4.x + sq4.y) + (sq4.z + sq4.w), sg_buf, sg, lane);
    if (tid == 0u) {
        inv_rms_out[ulong(row) * p.top_k + k] = rsqrt(tot / float(H) + p.eps);
    }
}

kernel void ergo_expert_wsum_f32(
    const device float* expert_out         [[buffer(0)]],
    const device float* inv_rms_in         [[buffer(1)]],
    const device uint* expert_inds         [[buffer(2)]],
    const device float* expert_weights     [[buffer(3)]],
    const device bfloat* expert_norm_scale [[buffer(4)]],
    device bfloat* out                     [[buffer(5)]],
    constant ErgoExpertCombineParams& p    [[buffer(6)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]]
) {
    uint row = gid.y;
    uint c = gid.x * 256u + uint(tid);
    if (row >= p.rows || c >= p.hidden) return;
    uint H = p.hidden;
    ulong base_slot = ulong(row) * p.top_k;
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint e = expert_inds[base_slot + k];
        float inv = inv_rms_in[base_slot + k];
        float wk = expert_weights[base_slot + k];
        float yv = expert_out[(base_slot + k) * H + c];
        bfloat y_norm = bfloat(yv * inv * float(expert_norm_scale[ulong(e) * H + c]));
        acc = fma(wk, float(y_norm), acc);
    }
    out[ulong(row) * H + c] = bfloat(acc);
}

// Fast BF16 weighted sum when expert outputs are already FWHT+sv+inv_rms+expert_norm_scale normed to bfloat!
kernel void ergo_expert_wsum_bf16(
    const device bfloat* expert_norm_out   [[buffer(0)]],
    const device float* expert_weights     [[buffer(1)]],
    device bfloat* out                     [[buffer(2)]],
    constant ErgoExpertCombineParams& p    [[buffer(3)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]]
) {
    uint row = gid.y;
    uint c = gid.x * 256u + uint(tid);
    if (row >= p.rows || c >= p.hidden) return;
    uint H = p.hidden;
    ulong base_slot = ulong(row) * p.top_k;
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float wk = expert_weights[base_slot + k];
        acc = fma(wk, float(expert_norm_out[(base_slot + k) * H + c]), acc);
    }
    out[ulong(row) * H + c] = bfloat(acc);
}


// ============================================================================
// 12. 512-Thread Register-Resident Fused Sublayer Boundary (H == 8192, precomputed spherical coefs!)
//     512 threads (16 simdgroups) x 16 elems/thread = 8192. Safe maxThreadsPerTG <= 512,
//     zero redundant device reads, zero exp()/sqrt() per token, 100% coalesced uint4/float4!
//     Grid: threadgroups(1, rows, 1) of 512 threads.
// ============================================================================
inline float ergo_tg_sum_512(float v, threadgroup float* sg_buf, ushort sg, ushort lane) {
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

kernel void ergo_residual_norm_f32_bf16_fast(
    const device bfloat* branch        [[buffer(0)]],
    const device bfloat* shared        [[buffer(1)]],
    const device float* shared_scale   [[buffer(2)]],
    const device float* post_w         [[buffer(3)]],
    const device float2* res_coefs     [[buffer(4)]],
    const device float* next_w         [[buffer(5)]],
    device float* residual             [[buffer(6)]],
    device bfloat* next_input          [[buffer(7)]],
    constant ErgoResidualNormParams& p [[buffer(8)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden; // 8192 -> 512 threads x 16 elems/thread (2 x 8-elem chunks)
    uint c0 = uint(tid) * 16u;
    ulong row_off = ulong(row) * H;
    ulong base = row_off + c0;

    threadgroup float sg_buf[17];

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
        float inv_s = rsqrt(ergo_tg_sum_512(sq_s, sg_buf, sg, lane) / float(H) + p.eps);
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
    float inv_b = rsqrt(ergo_tg_sum_512(sq_b, sg_buf, sg, lane) / float(H) + p.eps);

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
        float inv_r = rsqrt(ergo_tg_sum_512(sq_r, sg_buf, sg, lane) / float(H) + p.eps);
        uint4 outA, outB;
        outA.xy = as_type<uint2>(vec<bfloat, 4>(rn0 * inv_r * (*(const device float4*)(next_w + c0))));
        outA.zw = as_type<uint2>(vec<bfloat, 4>(rn1 * inv_r * (*(const device float4*)(next_w + c0 + 4u))));
        outB.xy = as_type<uint2>(vec<bfloat, 4>(rn2 * inv_r * (*(const device float4*)(next_w + c0 + 8u))));
        outB.zw = as_type<uint2>(vec<bfloat, 4>(rn3 * inv_r * (*(const device float4*)(next_w + c0 + 12u))));
        *(device uint4*)(next_input + base)      = outA;
        *(device uint4*)(next_input + base + 8u) = outB;
    }
}

// Fused expert weighted sum (from BF16 normed expert outputs) + shared RMSNorm+add + post_ffn_norm
// + spherical residual + next_norm (H == 8192, 512 threads). Eliminates 63 expert_wsum dispatches/barriers
// + delta_buf round-trip per step while preserving bit-exact BF16 rounding of expert_wsum_bf16.
// p.has_shared encodes top_k (e.g. 8; MoE layers always include the shared expert).
kernel void ergo_residual_norm_wsum_bf16_fast(
    const device bfloat* expert_norm_out [[buffer(0)]],
    const device bfloat* shared          [[buffer(1)]],
    const device float* shared_scale     [[buffer(2)]],
    const device float* post_w           [[buffer(3)]],
    const device float2* res_coefs       [[buffer(4)]],
    const device float* next_w           [[buffer(5)]],
    device float* residual               [[buffer(6)]],
    device bfloat* next_input            [[buffer(7)]],
    constant ErgoResidualNormParams& p   [[buffer(8)]],
    const device float* expert_weights   [[buffer(9)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden; // 8192 -> 512 threads x 16 elems/thread
    uint c0 = uint(tid) * 16u;
    ulong row_off = ulong(row) * H;
    ulong base = row_off + c0;

    threadgroup float sg_buf[17];

    const uint top_k = p.has_shared;
    const ulong base_slot = ulong(row) * top_k;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (uint k = 0u; k < top_k; ++k) {
        const float wk = expert_weights[base_slot + k];
        const ulong eb = (base_slot + k) * H + c0;
        const uint4 eA = *(const device uint4*)(expert_norm_out + eb);
        const uint4 eB = *(const device uint4*)(expert_norm_out + eb + 8u);
        a0 = fma(float4(wk), float4(as_type<vec<bfloat, 4>>(eA.xy)), a0);
        a1 = fma(float4(wk), float4(as_type<vec<bfloat, 4>>(eA.zw)), a1);
        a2 = fma(float4(wk), float4(as_type<vec<bfloat, 4>>(eB.xy)), a2);
        a3 = fma(float4(wk), float4(as_type<vec<bfloat, 4>>(eB.zw)), a3);
    }
    // Exact BF16 rounding matching ergo_expert_wsum_bf16 bit-for-bit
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
        float inv_s = rsqrt(ergo_tg_sum_512(sq_s, sg_buf, sg, lane) / float(H) + p.eps);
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
    float inv_b = rsqrt(ergo_tg_sum_512(sq_b, sg_buf, sg, lane) / float(H) + p.eps);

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
        float inv_r = rsqrt(ergo_tg_sum_512(sq_r, sg_buf, sg, lane) / float(H) + p.eps);
        uint4 outA, outB;
        outA.xy = as_type<uint2>(vec<bfloat, 4>(rn0 * inv_r * (*(const device float4*)(next_w + c0))));
        outA.zw = as_type<uint2>(vec<bfloat, 4>(rn1 * inv_r * (*(const device float4*)(next_w + c0 + 4u))));
        outB.xy = as_type<uint2>(vec<bfloat, 4>(rn2 * inv_r * (*(const device float4*)(next_w + c0 + 8u))));
        outB.zw = as_type<uint2>(vec<bfloat, 4>(rn3 * inv_r * (*(const device float4*)(next_w + c0 + 12u))));
        *(device uint4*)(next_input + base)      = outA;
        *(device uint4*)(next_input + base + 8u) = outB;
    }
}

// Fused residual_norm_fast + per-128-element INT8 quantizer (8 consecutive lanes = 128 elems, 0 extra barriers!)
// p.has_next_norm == 1: writes BOTH bfloat next_input AND int8 next_i8 + float next_sc
// p.has_next_norm == 2: writes ONLY int8 next_i8 + float next_sc (skips bfloat write for pre-wqkv!)

// Exact Randomized Hadamard Transform (RHT-512 = H_512 * diag(+-1)):
// Orthogonal (R^T R = I), 0 bytes smem, 0 barriers! Crushes outlier channels & ReLU^2 spikes (+10..20 dB SNR).
inline float ergo_rht_sign(uint i) {
    uint h = (i * 0x9E3779B1u) ^ (i >> 5);
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

inline void ergo_fwht16_reg(thread float (&v)[16]) {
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

inline void ergo_rht512_reg(thread float (&v)[16], uint c0, ushort lane) {
    ERGO_UNROLL for (uint j = 0u; j < 16u; ++j) v[j] *= ergo_rht_sign(c0 + j);
    ergo_fwht16_reg(v);
    ERGO_UNROLL for (uint j = 0u; j < 16u; ++j) {
        float x = v[j];
        ERGO_UNROLL for (uint mask = 1u; mask < 32u; mask <<= 1) {
            float pr = simd_shuffle_xor(x, ushort(mask));
            x = ((lane & mask) == 0u) ? (x + pr) : (pr - x);
        }
        v[j] = x * 0.04419417382415922f; // 1 / sqrt(512)
    }
}

// Fast BF16->BF16 RHT-512 for decode & small-batch verify (rows <= 63).
// Grid: threadgroups(k / 512, rows, 1) of 32 threads (1 SG per 512-block, 0 smem, 0 barriers!).
kernel void ergo_rht512_bf16(
    const device bfloat* X   [[buffer(0)]],
    device bfloat* Y         [[buffer(1)]],
    constant ErgoQ8Params& a [[buffer(2)]],
    uint2 gid                [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    uint c0 = gid.x * 512u + uint(lane) * 16u;
    if (row >= a.rows || c0 >= a.k) return;
    ulong off = ulong(row) * a.k + c0;
    uint4 xA = *(const device uint4*)(X + off);
    uint4 xB = *(const device uint4*)(X + off + 8u);
    float4 f0 = float4(as_type<vec<bfloat, 4>>(xA.xy));
    float4 f1 = float4(as_type<vec<bfloat, 4>>(xA.zw));
    float4 f2 = float4(as_type<vec<bfloat, 4>>(xB.xy));
    float4 f3 = float4(as_type<vec<bfloat, 4>>(xB.zw));
    float v[16] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                    f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w };
    ergo_rht512_reg(v, c0, lane);
    *(device vec<bfloat, 4>*)(Y + off +  0u) = vec<bfloat, 4>(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3]));
    *(device vec<bfloat, 4>*)(Y + off +  4u) = vec<bfloat, 4>(bfloat(v[4]), bfloat(v[5]), bfloat(v[6]), bfloat(v[7]));
    *(device vec<bfloat, 4>*)(Y + off +  8u) = vec<bfloat, 4>(bfloat(v[8]), bfloat(v[9]), bfloat(v[10]), bfloat(v[11]));
    *(device vec<bfloat, 4>*)(Y + off + 12u) = vec<bfloat, 4>(bfloat(v[12]), bfloat(v[13]), bfloat(v[14]), bfloat(v[15]));
}

// Bit-exact fused FP32 expert_wsum_f32 + shared RMSNorm+add + post_ffn_norm + spherical residual + next_norm (H == 8192).
// Eliminates 63 ergo_expert_wsum_f32 dispatches + 63 barriers + delta_buf round-trips per step with 0.000000 KL!
kernel void ergo_residual_norm_wsum_f32_fast(
    const device float* expert_out         [[buffer(0)]],
    const device bfloat* shared            [[buffer(1)]],
    const device float* shared_scale       [[buffer(2)]],
    const device float* post_w             [[buffer(3)]],
    const device float2* res_coefs         [[buffer(4)]],
    const device float* next_w             [[buffer(5)]],
    device float* residual                 [[buffer(6)]],
    device bfloat* next_input              [[buffer(7)]],
    constant ErgoResidualNormParams& p     [[buffer(8)]],
    const device float* inv_rms_in         [[buffer(9)]],
    const device uint* expert_inds         [[buffer(10)]],
    const device float* expert_weights     [[buffer(11)]],
    const device bfloat* expert_norm_scale [[buffer(12)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden; // 8192 -> 512 threads x 16 elems/thread
    uint c0 = uint(tid) * 16u;
    ulong row_off = ulong(row) * H;
    ulong base = row_off + c0;

    threadgroup float sg_buf[17];

    const uint top_k = p.has_shared;
    const ulong base_slot = ulong(row) * top_k;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (uint k = 0u; k < top_k; ++k) {
        const uint e = expert_inds[base_slot + k];
        const float inv = inv_rms_in[base_slot + k];
        const float wk = expert_weights[base_slot + k];
        const ulong eb = (base_slot + k) * H + c0;
        const ulong nb = ulong(e) * H + c0;
        const float4 y0 = *(const device float4*)(expert_out + eb);
        const float4 y1 = *(const device float4*)(expert_out + eb + 4u);
        const float4 y2 = *(const device float4*)(expert_out + eb + 8u);
        const float4 y3 = *(const device float4*)(expert_out + eb + 12u);
        const uint4 nA = *(const device uint4*)(expert_norm_scale + nb);
        const uint4 nB = *(const device uint4*)(expert_norm_scale + nb + 8u);
        const float4 yn0 = float4(vec<bfloat, 4>(y0 * inv * float4(as_type<vec<bfloat, 4>>(nA.xy))));
        const float4 yn1 = float4(vec<bfloat, 4>(y1 * inv * float4(as_type<vec<bfloat, 4>>(nA.zw))));
        const float4 yn2 = float4(vec<bfloat, 4>(y2 * inv * float4(as_type<vec<bfloat, 4>>(nB.xy))));
        const float4 yn3 = float4(vec<bfloat, 4>(y3 * inv * float4(as_type<vec<bfloat, 4>>(nB.zw))));
        a0 = fma(float4(wk), yn0, a0);
        a1 = fma(float4(wk), yn1, a1);
        a2 = fma(float4(wk), yn2, a2);
        a3 = fma(float4(wk), yn3, a3);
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
        float inv_s = rsqrt(ergo_tg_sum_512(sq_s, sg_buf, sg, lane) / float(H) + p.eps);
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
    float inv_b = rsqrt(ergo_tg_sum_512(sq_b, sg_buf, sg, lane) / float(H) + p.eps);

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
        float inv_r = rsqrt(ergo_tg_sum_512(sq_r, sg_buf, sg, lane) / float(H) + p.eps);
        uint4 outA, outB;
        outA.xy = as_type<uint2>(vec<bfloat, 4>(rn0 * inv_r * (*(const device float4*)(next_w + c0))));
        outA.zw = as_type<uint2>(vec<bfloat, 4>(rn1 * inv_r * (*(const device float4*)(next_w + c0 + 4u))));
        outB.xy = as_type<uint2>(vec<bfloat, 4>(rn2 * inv_r * (*(const device float4*)(next_w + c0 + 8u))));
        outB.zw = as_type<uint2>(vec<bfloat, 4>(rn3 * inv_r * (*(const device float4*)(next_w + c0 + 12u))));
        *(device uint4*)(next_input + base)      = outA;
        *(device uint4*)(next_input + base + 8u) = outB;
    }
}

kernel void ergo_residual_norm_f32_bf16_i8_fast(
    const device bfloat* branch        [[buffer(0)]],
    const device bfloat* shared        [[buffer(1)]],
    const device float* shared_scale   [[buffer(2)]],
    const device float* post_w         [[buffer(3)]],
    const device float2* res_coefs     [[buffer(4)]],
    const device float* next_w         [[buffer(5)]],
    device float* residual             [[buffer(6)]],
    device bfloat* next_input          [[buffer(7)]],
    constant ErgoResidualNormParams& p [[buffer(8)]],
    device int8_t* next_i8             [[buffer(9)]],
    device float* next_sc              [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;
    uint c0 = uint(tid) * 16u;
    ulong row_off = ulong(row) * H;
    ulong base = row_off + c0;

    threadgroup float sg_buf[17];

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
        float inv_s = rsqrt(ergo_tg_sum_512(sq_s, sg_buf, sg, lane) / float(H) + p.eps);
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
    float inv_b = rsqrt(ergo_tg_sum_512(sq_b, sg_buf, sg, lane) / float(H) + p.eps);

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
        float inv_r = rsqrt(ergo_tg_sum_512(sq_r, sg_buf, sg, lane) / float(H) + p.eps);
        vec<bfloat, 4> y0 = vec<bfloat, 4>(rn0 * inv_r * (*(const device float4*)(next_w + c0)));
        vec<bfloat, 4> y1 = vec<bfloat, 4>(rn1 * inv_r * (*(const device float4*)(next_w + c0 + 4u)));
        vec<bfloat, 4> y2 = vec<bfloat, 4>(rn2 * inv_r * (*(const device float4*)(next_w + c0 + 8u)));
        vec<bfloat, 4> y3 = vec<bfloat, 4>(rn3 * inv_r * (*(const device float4*)(next_w + c0 + 12u)));
        if (p.has_next_norm == 1u || p.has_next_norm == 3u || p.has_next_norm == 5u) {
            uint4 outA, outB;
            outA.xy = as_type<uint2>(y0);
            outA.zw = as_type<uint2>(y1);
            outB.xy = as_type<uint2>(y2);
            outB.zw = as_type<uint2>(y3);
            *(device uint4*)(next_input + base)      = outA;
            *(device uint4*)(next_input + base + 8u) = outB;
        }
        float4 f0 = float4(y0), f1 = float4(y1), f2 = float4(y2), f3 = float4(y3);
        if (p.has_next_norm >= 5u) {
            float v[16] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                            f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w };
            ergo_rht512_reg(v, c0, lane);
            f0 = float4(v[0], v[1], v[2], v[3]);
            f1 = float4(v[4], v[5], v[6], v[7]);
            f2 = float4(v[8], v[9], v[10], v[11]);
            f3 = float4(v[12], v[13], v[14], v[15]);
        }
        float4 am = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        float amax = max(max(am.x, am.y), max(am.z, am.w));
        if (p.has_next_norm >= 3u) {
            amax = simd_max(amax);
            if (lane == 0u) sg_buf[sg] = amax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float v = (lane < 16u) ? sg_buf[lane] : 0.0f;
                v = simd_max(v);
                if (lane == 0u) sg_buf[16] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            amax = sg_buf[16];
        } else {
            amax = max(amax, simd_shuffle_xor(amax, 1));
            amax = max(amax, simd_shuffle_xor(amax, 2));
            amax = max(amax, simd_shuffle_xor(amax, 4));
        }
        float sc = amax * (1.0f / 127.0f);
        float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint4 qpack;
        qpack.x = as_type<uint>(char4(clamp(rint(f0 * inv_sc), float4(-127.0f), float4(127.0f))));
        qpack.y = as_type<uint>(char4(clamp(rint(f1 * inv_sc), float4(-127.0f), float4(127.0f))));
        qpack.z = as_type<uint>(char4(clamp(rint(f2 * inv_sc), float4(-127.0f), float4(127.0f))));
        qpack.w = as_type<uint>(char4(clamp(rint(f3 * inv_sc), float4(-127.0f), float4(127.0f))));
        *(device uint4*)(next_i8 + base) = qpack;
        if (p.has_next_norm >= 3u) {
            if (tid == 0u) next_sc[row] = sc;
        } else {
            if ((tid & 7u) == 0u) next_sc[ulong(row) * (H >> 7) + (tid >> 3)] = sc;
        }
    }
}

// ============================================================================
// 13. 8-Head GQA Group-Shared + Split-K Flash Attention (rows <= 8, HD=128, 8 Q / KV)
//     Stage 1: Grid (num_kv_heads=8, split_k=8, rows) of 256 threads (8 SGs = 8 Q heads!)
//              Reads K/V ONCE per 8 Q heads (8x less KV cache traffic!) in 4-token tiles.
//     Stage 2: Grid (num_heads=64, rows, 1) of 32 threads -> merges 8 splits into BF16 out.
// ============================================================================
struct ErgoAttnSplitParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;
    uint  sliding_window;
    uint  split_k;
    float scale;
    uint  tree_base_pos;
};

// Bit-exact 8-token vec4-staged Multi-Row Shared-KV GQA-8 Split-K Flash Attention!
// Shares K/V tile DRAM loads across up to MAX_R rows (4x-8x less KV bandwidth on VERIFY4/8)
// and doubles tile size to 8 tokens with 64-bit coalesced vec<bfloat,4> loads (2x fewer barriers).
// Grid: threadgroups(num_kv_heads=8, split_k, ceil(rows / MAX_R)) of 256 threads (8 SGs = 8 Q heads).
template <uint MAX_R>
kernel void ergo_flash_attn_gqa8_split_mr_kernel(
    const device bfloat* q_in    [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device uint* seq_lens  [[buffer(3)]],
    device float* part_o         [[buffer(4)]], // [rows, num_heads, split_k, 128]
    device float* part_ml        [[buffer(5)]], // [rows, num_heads, split_k, 2]
    constant ErgoAttnSplitParams& p [[buffer(6)]],
    const device uint4* tree_masks  [[buffer(7)]],
    const device uint* positions    [[buffer(8)]],
    uint3 grp                    [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint kv_head = grp.x;
    uint sp = grp.y;
    uint row0 = grp.z * MAX_R;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || row0 >= p.rows) return;

    uint n_r = min(MAX_R, p.rows - row0);
    uint head = kv_head * 8u + uint(sg);
    uint d0 = uint(lane) * 4u;

    uint sl[MAX_R];
    uint sw[MAX_R];
    uint tmask[MAX_R];
    float4 q4[MAX_R];
    float m_val[MAX_R];
    float l_val[MAX_R];
    float4 acc[MAX_R];

    uint min_sw = 0xFFFFFFFFu;
    uint max_sw = 0u;
    uint min_sl = 0xFFFFFFFFu;
    uint max_sl = 0u;

    ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
        if (r < n_r) {
            uint row = row0 + r;
            uint s_len = seq_lens[row];
            uint eff_sl = (p.tree_base_pos != 0xFFFFFFFFu) ? (positions[row] + 1u) : s_len;
            uint s_sw = (p.sliding_window != 0u && eff_sl > p.sliding_window) ? (eff_sl - p.sliding_window) : 0u;
            sl[r] = s_len;
            sw[r] = s_sw;
            tmask[r] = (p.tree_base_pos != 0xFFFFFFFFu) ? tree_masks[row].x : 0xFFFFFFFFu;
            min_sw = min(min_sw, s_sw);
            max_sw = max(max_sw, s_sw);
            min_sl = min(min_sl, s_len);
            max_sl = max(max_sl, s_len);
            const device bfloat* q_ptr = q_in + (ulong(row) * p.num_heads + head) * 128ul + d0;
            q4[r] = float4(*(const device vec<bfloat, 4>*)q_ptr) * p.scale;
        } else {
            sl[r] = 0u; sw[r] = 0u; tmask[r] = 0u; q4[r] = float4(0.0f);
        }
        m_val[r] = -INFINITY;
        l_val[r] = 0.0f;
        acc[r] = float4(0.0f);
    }

    uint active = (max_sl > min_sw) ? (max_sl - min_sw) : 0u;
    uint per_sp = (active + p.split_k - 1u) / p.split_k;
    uint t0 = min_sw + sp * per_sp;
    uint t1 = min(t0 + per_sp, max_sl);

    if (t0 >= t1) {
        if (lane == 0u) {
            ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
                if (r < n_r) {
                    ulong ml_idx = ((ulong(row0 + r) * p.num_heads + head) * p.split_k + sp) * 2ul;
                    part_ml[ml_idx] = -INFINITY;
                    part_ml[ml_idx + 1ul] = 0.0f;
                }
            }
        }
        return;
    }

    ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    ulong kh_off = ulong(kv_head) * 128ul;

    // Cooperative 8-token KV staging: 256 threads load 8 tokens x 128 bfloats (4 bfloats/thread = 64-bit coalesced!)
    threadgroup bfloat sm_k[8][128];
    threadgroup bfloat sm_v[8][128];
    uint ld_tok = uint(tid) >> 5;         // 0..7
    uint ld_d   = (uint(tid) & 31u) * 4u; // 0, 4, ..., 124

    for (uint tb = t0; tb < t1; tb += 8u) {
        uint cnt = min(8u, t1 - tb);
        if (ld_tok < cnt) {
            uint t = tb + ld_tok;
            uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
            ulong off = ulong(slot) * kv_stride + kh_off + ld_d;
            *(threadgroup vec<bfloat, 4>*)(sm_k[ld_tok] + ld_d) = *(const device vec<bfloat, 4>*)(k_cache + off);
            *(threadgroup vec<bfloat, 4>*)(sm_v[ld_tok] + ld_d) = *(const device vec<bfloat, 4>*)(v_cache + off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool all_valid = (tb >= max_sw) && (tb + cnt <= min_sl) && (tb + cnt <= p.tree_base_pos);
        if (all_valid) {
            for (uint j = 0u; j < cnt; ++j) {
                float4 k4 = float4(*(const threadgroup vec<bfloat, 4>*)(sm_k[j] + d0));
                float4 v4 = float4(*(const threadgroup vec<bfloat, 4>*)(sm_v[j] + d0));
                ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
                    if (r < n_r) {
                        float score = simd_sum(dot(q4[r], k4));
                        float new_m = max(m_val[r], score);
                        float alpha = (m_val[r] == -INFINITY) ? 0.0f : exp(m_val[r] - new_m);
                        float prob = exp(score - new_m);
                        l_val[r] = fma(l_val[r], alpha, prob);
                        m_val[r] = new_m;
                        acc[r] = fma(acc[r], float4(alpha), v4 * prob);
                    }
                }
            }
        } else {
            for (uint j = 0u; j < cnt; ++j) {
                uint t = tb + j;
                float4 k4 = float4(*(const threadgroup vec<bfloat, 4>*)(sm_k[j] + d0));
                float4 v4 = float4(*(const threadgroup vec<bfloat, 4>*)(sm_v[j] + d0));
                ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
                    if (r < n_r && t >= sw[r] && t < sl[r] && (t < p.tree_base_pos || (((tmask[r] >> (t - p.tree_base_pos)) & 1u) != 0u))) {
                        float score = simd_sum(dot(q4[r], k4));
                        float new_m = max(m_val[r], score);
                        float alpha = (m_val[r] == -INFINITY) ? 0.0f : exp(m_val[r] - new_m);
                        float prob = exp(score - new_m);
                        l_val[r] = fma(l_val[r], alpha, prob);
                        m_val[r] = new_m;
                        acc[r] = fma(acc[r], float4(alpha), v4 * prob);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
        if (r < n_r) {
            ulong ml_idx = ((ulong(row0 + r) * p.num_heads + head) * p.split_k + sp) * 2ul;
            ulong o_base = ((ulong(row0 + r) * p.num_heads + head) * p.split_k + sp) * 128ul;
            if (lane == 0u) {
                part_ml[ml_idx] = m_val[r];
                part_ml[ml_idx + 1ul] = l_val[r];
            }
            *(device float4*)(part_o + o_base + d0) = acc[r];
        }
    }
}

template [[host_name("ergo_flash_attn_gqa8_split")]]    kernel void ergo_flash_attn_gqa8_split_mr_kernel<1u>(const device bfloat*, const device bfloat*, const device bfloat*, const device uint*, device float*, device float*, constant ErgoAttnSplitParams&, const device uint4*, const device uint*, uint3, ushort, ushort, ushort);
template [[host_name("ergo_flash_attn_gqa8_split_r4")]] kernel void ergo_flash_attn_gqa8_split_mr_kernel<4u>(const device bfloat*, const device bfloat*, const device bfloat*, const device uint*, device float*, device float*, constant ErgoAttnSplitParams&, const device uint4*, const device uint*, uint3, ushort, ushort, ushort);
template [[host_name("ergo_flash_attn_gqa8_split_r8")]] kernel void ergo_flash_attn_gqa8_split_mr_kernel<8u>(const device bfloat*, const device bfloat*, const device bfloat*, const device uint*, device float*, device float*, constant ErgoAttnSplitParams&, const device uint4*, const device uint*, uint3, ushort, ushort, ushort);

kernel void ergo_flash_attn_merge(
    const device float* part_o   [[buffer(0)]],
    const device float* part_ml  [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant ErgoAttnSplitParams& p [[buffer(3)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint head = grp.x;
    uint row = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;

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
    *(device vec<bfloat, 4>*)(out + head_idx * 128ul + d0) = vec<bfloat, 4>(acc * inv_l);
}

// Per-row INT8 decode/small-batch GEMV (ZERO per-group scale loads inside K-loop!)
template <uint MODE>
inline void ergo_q8_mv1_perrow_impl(
    const device bfloat* X,
    const device char* Wp,
    const device float* Ws,
    device bfloat* Y,
    constant ErgoQ8Params& a,
    uint tg_x,
    ushort sg,
    ushort lane
) {
    const uint n = (tg_x * 4u + uint(sg)) * 2u + (uint(lane) >> 4);
    const uint c = uint(lane) & 15u;
    if (n >= a.n) return;
    const uint groups = a.k >> 5;
    const device char* wp = Wp + ulong(n) * a.k;

    float acc = 0.0f;
    for (uint g = c; g < groups; g += 16u) {
        const device uint4* wp16 = (const device uint4*)(wp + 32u * g);
        const uint4 wlo = wp16[0];
        const uint4 whi = wp16[1];
        const device uint4* x16 = (const device uint4*)(X + 32u * g);
        const uint4 x0 = x16[0], x1 = x16[1], x2 = x16[2], x3 = x16[3];
        acc += dot(float4(as_type<vec<bfloat, 4>>(x0.xy)), float4(as_type<char4>(wlo.x)))
             + dot(float4(as_type<vec<bfloat, 4>>(x0.zw)), float4(as_type<char4>(wlo.y)))
             + dot(float4(as_type<vec<bfloat, 4>>(x1.xy)), float4(as_type<char4>(wlo.z)))
             + dot(float4(as_type<vec<bfloat, 4>>(x1.zw)), float4(as_type<char4>(wlo.w)))
             + dot(float4(as_type<vec<bfloat, 4>>(x2.xy)), float4(as_type<char4>(whi.x)))
             + dot(float4(as_type<vec<bfloat, 4>>(x2.zw)), float4(as_type<char4>(whi.y)))
             + dot(float4(as_type<vec<bfloat, 4>>(x3.xy)), float4(as_type<char4>(whi.z)))
             + dot(float4(as_type<vec<bfloat, 4>>(x3.zw)), float4(as_type<char4>(whi.w)));
    }
    const float s = ergo_xtree16(acc) * Ws[n];
    if (c == 0u) {
        if (MODE == 1u) {
            const float v = max(float(bfloat(s)), 0.0f);
            Y[n] = bfloat(v * v);
        } else {
            Y[n] = (a.add_res != 0u) ? bfloat(float(Y[n]) + s) : bfloat(s);
        }
    }
}

kernel void ergo_q8_mv1_perrow_bf16(
    const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
    const device float* Ws [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
) { ergo_q8_mv1_perrow_impl<0u>(X, Wp, Ws, Y, a, tg_x, sg, lane); }

kernel void ergo_q8_mv1_perrow_relu2(
    const device bfloat* X [[buffer(0)]], const device char* Wp [[buffer(1)]],
    const device float* Ws [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant ErgoQ8Params& a [[buffer(4)]], uint tg_x [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
) { ergo_q8_mv1_perrow_impl<1u>(X, Wp, Ws, Y, a, tg_x, sg, lane); }

// ============================================================================
// Page-Local Tiled [N/512][K/32][32][512] Sparse Q8 g32 GEMV (rows == 1)
// Exploits exact ReLU^2 zeros (95.8% L0 dense_down, 83.3% shared_down) -> 6.76x faster, bit-exact g32!
// ============================================================================
struct ErgoSparseQ8Params {
    uint n;       // multiple of 512 (8192)
    uint k;       // multiple of 32 (8192 or 24576)
    uint split_k; // 16
    uint add_res; // 0 = overwrite, 1 = Y += out
};

kernel void ergo_compact_x_g32_r1(
    const device bfloat* X          [[buffer(0)]],
    device uint* grp_cnt            [[buffer(1)]],
    device uchar* nz_k              [[buffer(2)]],
    device float* nz_x              [[buffer(3)]],
    constant ErgoSparseQ8Params& p  [[buffer(4)]],
    uint gid                        [[threadgroup_position_in_grid]],
    ushort lane                     [[thread_index_in_simdgroup]]
) {
    uint g = gid;
    if (g >= (p.k >> 5)) return;
    float xv = float(X[(g << 5) + uint(lane)]);
    bool nz = (xv != 0.0f);
    uint nz_u = nz ? 1u : 0u;
    uint rank = simd_prefix_exclusive_sum(nz_u);
    uint cnt = simd_sum(nz_u);
    if (nz) {
        uint idx = (g << 5) + rank;
        nz_k[idx] = uchar(lane);
        nz_x[idx] = xv;
    }
    if (lane == 0u) grp_cnt[g] = cnt;
}

kernel void ergo_q8_sparse_tiled_u4_r1(
    const device int8_t* W_tile     [[buffer(0)]], // [N/512][K/32][32][512] (16 KiB = 1 page per g32)
    const device half* S_tile       [[buffer(1)]], // [N/512][K/32][512]
    const device uint* grp_cnt      [[buffer(2)]],
    const device uchar* nz_k        [[buffer(3)]],
    const device float* nz_x        [[buffer(4)]],
    device float* part              [[buffer(5)]], // [split_k, N]
    constant ErgoSparseQ8Params& p  [[buffer(6)]],
    uint2 gid                       [[threadgroup_position_in_grid]],
    ushort sg                       [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]]
) {
    uint nt = gid.x, sk = gid.y;
    uint n_tiles = p.n >> 9;
    if (nt >= n_tiles || sk >= p.split_k) return;
    uint n_g = p.k >> 5;
    uint g0 = (sk * n_g) / p.split_k;
    uint g1 = ((sk + 1u) * n_g) / p.split_k;

    const device int8_t* wt_base = W_tile + ulong(nt) * n_g * (32ul * 512ul);
    const device half* st_base = S_tile + ulong(nt) * n_g * 512ul;
    uint col_off = uint(lane) * 16u;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (uint g = g0 + uint(sg); g < g1; g += 8u) {
        uint cnt = grp_cnt[g];
        if (cnt == 0u) continue;
        uint base = g << 5;
        const device int8_t* wg = wt_base + ulong(g) * (32ul * 512ul) + col_off;
        float4 ga0 = float4(0.0f), ga1 = float4(0.0f), ga2 = float4(0.0f), ga3 = float4(0.0f);
        for (uint i = 0u; i < cnt; ++i) {
            uint k_in = uint(nz_k[base + i]);
            float xv = nz_x[base + i];
            uint4 w = *(const device uint4*)(wg + ulong(k_in) * 512ul);
            ga0 = fma(float4(as_type<char4>(w.x)), xv, ga0);
            ga1 = fma(float4(as_type<char4>(w.y)), xv, ga1);
            ga2 = fma(float4(as_type<char4>(w.z)), xv, ga2);
            ga3 = fma(float4(as_type<char4>(w.w)), xv, ga3);
        }
        const device half4* sc4 = (const device half4*)(st_base + ulong(g) * 512ul + col_off);
        a0 = fma(ga0, float4(sc4[0]), a0);
        a1 = fma(ga1, float4(sc4[1]), a1);
        a2 = fma(ga2, float4(sc4[2]), a2);
        a3 = fma(ga3, float4(sc4[3]), a3);
    }

    threadgroup float4 red[8][32];
    device float* dst = part + ulong(sk) * p.n + ulong(nt) * 512ul + col_off;
    red[sg][lane] = a0; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) *(device float4*)(dst + 0u)  = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane] + red[4][lane] + red[5][lane] + red[6][lane] + red[7][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    red[sg][lane] = a1; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) *(device float4*)(dst + 4u)  = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane] + red[4][lane] + red[5][lane] + red[6][lane] + red[7][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    red[sg][lane] = a2; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) *(device float4*)(dst + 8u)  = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane] + red[4][lane] + red[5][lane] + red[6][lane] + red[7][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    red[sg][lane] = a3; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) *(device float4*)(dst + 12u) = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane] + red[4][lane] + red[5][lane] + red[6][lane] + red[7][lane];
}

kernel void ergo_q8_sparse_reduce_bf16(
    const device float* part        [[buffer(0)]],
    device bfloat* Y                [[buffer(1)]],
    constant ErgoSparseQ8Params& p  [[buffer(2)]],
    uint gid                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint col = gid * 1024u + tid * 4u;
    if (col + 4u > p.n) return;
    float4 acc = float4(0.0f);
    for (uint sk = 0u; sk < p.split_k; ++sk) {
        acc += *(const device float4*)(part + ulong(sk) * p.n + col);
    }
    if (p.add_res != 0u) {
        uint2 old_u = *(const device uint2*)(Y + col);
        acc += float4(as_type<vec<bfloat, 4>>(old_u));
    }
    *(device uint2*)(Y + col) = as_type<uint2>(vec<bfloat, 4>(acc));
}


// ============================================================================
// 128K Global Head-Major Attention + Optional Q8 KV & FWHT-128 Rotation
// ============================================================================
struct ErgoGlobalQkParams {
    uint  rows;
    uint  num_heads;    // 64 normally, 0 for L63 prefill KV-only skip
    uint  num_kv_heads; // 8
    uint  head_dim;     // 128
    uint  qkv_stride;
    uint  max_ctx;      // Head-Major stride per kv_head
    uint  h128_mode;    // 0 = none, 1 = rotate Q&K, 2 = rotate Q&K&V
    float eps;
};

struct ErgoLocalCopyParams {
    uint  pos_start;
    uint  count;
    uint  src_ring;
    uint  dst_ring;
    uint  kv_width;     // 1024 bf16 (8 * 128)
};

struct ErgoGlobalSplitParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  max_ctx;
    uint  split_k;
    float scale;
    uint  tree_base_pos; // 0xFFFFFFFFu = linear chain
    uint  h128_v;        // 1 = apply H_128 un-rotation in merge
};

// Exact 128-point orthogonal Walsh-Hadamard transform H_128 (H_128^T = H_128, H_128^2 = I).
// Mapping 1 (strided): lane l in [0..31] owns indices {2*l, 2*l+1, 2*l+64, 2*l+65}.
inline void ergo_fwht128_strided(thread float& x0, thread float& x1, thread float& x2, thread float& x3, ushort lane) {
    float a0 = x0 + x1, a1 = x0 - x1;
    float a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x2 = a0 - a2;
    x1 = a1 + a3; x3 = a1 - a3;
    ERGO_UNROLL for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
        float s = ((lane & mask) == 0u) ? 1.0f : -1.0f;
        float o0 = simd_shuffle_xor(x0, mask);
        float o1 = simd_shuffle_xor(x1, mask);
        float o2 = simd_shuffle_xor(x2, mask);
        float o3 = simd_shuffle_xor(x3, mask);
        x0 = s * x0 + o0;
        x1 = s * x1 + o1;
        x2 = s * x2 + o2;
        x3 = s * x3 + o3;
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    x0 *= INV_SQRT128; x1 *= INV_SQRT128; x2 *= INV_SQRT128; x3 *= INV_SQRT128;
}

// Mapping 2 (contiguous): lane l in [0..31] owns indices {4*l, 4*l+1, 4*l+2, 4*l+3}.
// Computes the EXACT same symmetric H_128 matrix as ergo_fwht128_strided!
inline void ergo_fwht128_contig(thread float4& v, ushort lane) {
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

// Compact local SWA ring <-> shared prefill staging copy (1024 bf16 = 128 uint4 -> 256 threads copy K & V in 1 uint4/thread!)
kernel void ergo_local_kv_copy(
    const device bfloat* src_k [[buffer(0)]],
    const device bfloat* src_v [[buffer(1)]],
    device bfloat* dst_k       [[buffer(2)]],
    device bfloat* dst_v       [[buffer(3)]],
    constant ErgoLocalCopyParams& p [[buffer(4)]],
    uint gid                   [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]]
) {
    if (gid >= p.count) return;
    uint pos = p.pos_start + gid;
    uint s_slot = pos % p.src_ring;
    uint d_slot = pos % p.dst_ring;
    uint n_u4 = p.kv_width >> 3; // 128 for kv_width=1024
    if (tid < n_u4) {
        ulong so = ulong(s_slot) * p.kv_width + uint(tid) * 8u;
        ulong do_ = ulong(d_slot) * p.kv_width + uint(tid) * 8u;
        *(device uint4*)(dst_k + do_) = *(const device uint4*)(src_k + so);
    } else if (tid < 2u * n_u4) {
        uint c = uint(tid - n_u4) * 8u;
        ulong so = ulong(s_slot) * p.kv_width + c;
        ulong do_ = ulong(d_slot) * p.kv_width + c;
        *(device uint4*)(dst_v + do_) = *(const device uint4*)(src_v + so);
    }
}

// Global NoPE QK RMSNorm -> BF16 Head-Major [kv_head, max_ctx, 128]
kernel void ergo_qk_norm_global_hm_bf16(
    const device bfloat* qkv_buf   [[buffer(0)]],
    const device float* q_norm     [[buffer(1)]],
    const device float* k_norm     [[buffer(2)]],
    const device uint* kv_slots    [[buffer(3)]],
    device bfloat* q_out           [[buffer(4)]],
    device bfloat* k_cache         [[buffer(5)]],
    device bfloat* v_cache         [[buffer(6)]],
    constant ErgoGlobalQkParams& p [[buffer(7)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.rows || idx >= (p.num_heads + p.num_kv_heads)) return;

    const uint hd = 128u;
    const device bfloat* row_ptr = qkv_buf + ulong(row) * p.qkv_stride;
    uint i0 = uint(lane);
    uint i1 = uint(lane) + 32u;

    if (idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * hd;
        device bfloat* dst = q_out + (ulong(row) * p.num_heads + idx) * hd;
        float a0 = float(src[2u * i0]), b0 = float(src[2u * i0 + 1u]);
        float a1 = float(src[2u * i1]), b1 = float(src[2u * i1 + 1u]);
        float sq = fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1)));
        float inv = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
        dst[2u * i0]      = bfloat(a0 * inv * q_norm[2u * i0]);
        dst[2u * i0 + 1u] = bfloat(b0 * inv * q_norm[2u * i0 + 1u]);
        dst[2u * i1]      = bfloat(a1 * inv * q_norm[2u * i1]);
        dst[2u * i1 + 1u] = bfloat(b1 * inv * q_norm[2u * i1 + 1u]);
        return;
    }

    uint kh = idx - p.num_heads;
    uint slot = kv_slots[row];
    const device bfloat* k_src = row_ptr + ulong(p.num_heads + kh) * hd;
    const device bfloat* v_src = row_ptr + ulong(p.num_heads + p.num_kv_heads + kh) * hd;
    ulong hm_off = (ulong(kh) * ulong(p.max_ctx) + ulong(slot)) * hd;
    device bfloat* k_dst = k_cache + hm_off;
    device bfloat* v_dst = v_cache + hm_off;

    float a0 = float(k_src[2u * i0]), b0 = float(k_src[2u * i0 + 1u]);
    float a1 = float(k_src[2u * i1]), b1 = float(k_src[2u * i1 + 1u]);
    float sq = fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1)));
    float inv = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);

    k_dst[2u * i0]      = bfloat(a0 * inv * k_norm[2u * i0]);
    k_dst[2u * i0 + 1u] = bfloat(b0 * inv * k_norm[2u * i0 + 1u]);
    k_dst[2u * i1]      = bfloat(a1 * inv * k_norm[2u * i1]);
    k_dst[2u * i1 + 1u] = bfloat(b1 * inv * k_norm[2u * i1 + 1u]);
    v_dst[2u * i0]      = v_src[2u * i0];
    v_dst[2u * i0 + 1u] = v_src[2u * i0 + 1u];
    v_dst[2u * i1]      = v_src[2u * i1];
    v_dst[2u * i1 + 1u] = v_src[2u * i1 + 1u];
}

// Global NoPE QK RMSNorm + optional H_128 rotation -> INT8 Head-Major KV + BF16 & INT8 Q
kernel void ergo_qk_norm_global_hm_i8(
    const device bfloat* qkv_buf   [[buffer(0)]],
    const device float* q_norm     [[buffer(1)]],
    const device float* k_norm     [[buffer(2)]],
    const device uint* kv_slots    [[buffer(3)]],
    device bfloat* q_out_bf        [[buffer(4)]],
    device int8_t* q_out_i8        [[buffer(5)]],
    device float*  q_out_sc        [[buffer(6)]],
    device int8_t* k_cache         [[buffer(7)]],
    device float*  k_sc            [[buffer(8)]],
    device int8_t* v_cache         [[buffer(9)]],
    device float*  v_sc            [[buffer(10)]],
    constant ErgoGlobalQkParams& p [[buffer(11)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.rows || idx >= (p.num_heads + p.num_kv_heads)) return;

    const uint hd = 128u;
    const device bfloat* row_ptr = qkv_buf + ulong(row) * p.qkv_stride;
    uint i0 = uint(lane);
    uint i1 = uint(lane) + 32u;

    if (idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * hd;
        ulong q_idx = ulong(row) * p.num_heads + idx;
        device bfloat* d_bf = q_out_bf + q_idx * hd;
        device int8_t* d_i8 = q_out_i8 + q_idx * hd;

        float a0 = float(src[2u * i0]), b0 = float(src[2u * i0 + 1u]);
        float a1 = float(src[2u * i1]), b1 = float(src[2u * i1 + 1u]);
        float sq = fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1)));
        float inv = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
        float x0 = float(bfloat(a0 * inv * q_norm[2u * i0]));
        float x1 = float(bfloat(b0 * inv * q_norm[2u * i0 + 1u]));
        float x2 = float(bfloat(a1 * inv * q_norm[2u * i1]));
        float x3 = float(bfloat(b1 * inv * q_norm[2u * i1 + 1u]));
        if (p.h128_mode >= 1u) ergo_fwht128_strided(x0, x1, x2, x3, lane);

        d_bf[2u * i0]      = bfloat(x0);
        d_bf[2u * i0 + 1u] = bfloat(x1);
        d_bf[2u * i1]      = bfloat(x2);
        d_bf[2u * i1 + 1u] = bfloat(x3);

        float amax = simd_max(max(max(abs(x0), abs(x1)), max(abs(x2), abs(x3))));
        float sc = amax * (1.0f / 127.0f);
        float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        d_i8[2u * i0]      = int8_t(clamp(rint(x0 * inv_q), -127.0f, 127.0f));
        d_i8[2u * i0 + 1u] = int8_t(clamp(rint(x1 * inv_q), -127.0f, 127.0f));
        d_i8[2u * i1]      = int8_t(clamp(rint(x2 * inv_q), -127.0f, 127.0f));
        d_i8[2u * i1 + 1u] = int8_t(clamp(rint(x3 * inv_q), -127.0f, 127.0f));
        if (lane == 0u) q_out_sc[q_idx] = sc;
        return;
    }

    uint kh = idx - p.num_heads;
    uint slot = kv_slots[row];
    const device bfloat* k_src = row_ptr + ulong(p.num_heads + kh) * hd;
    const device bfloat* v_src = row_ptr + ulong(p.num_heads + p.num_kv_heads + kh) * hd;
    ulong sc_idx = ulong(kh) * ulong(p.max_ctx) + ulong(slot);
    device int8_t* k_dst = k_cache + sc_idx * hd;
    device int8_t* v_dst = v_cache + sc_idx * hd;

    float a0 = float(k_src[2u * i0]), b0 = float(k_src[2u * i0 + 1u]);
    float a1 = float(k_src[2u * i1]), b1 = float(k_src[2u * i1 + 1u]);
    float sq = fma(a0, a0, fma(b0, b0, fma(a1, a1, b1 * b1)));
    float inv = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
    float k0 = float(bfloat(a0 * inv * k_norm[2u * i0]));
    float k1 = float(bfloat(b0 * inv * k_norm[2u * i0 + 1u]));
    float k2 = float(bfloat(a1 * inv * k_norm[2u * i1]));
    float k3 = float(bfloat(b1 * inv * k_norm[2u * i1 + 1u]));
    if (p.h128_mode >= 1u) ergo_fwht128_strided(k0, k1, k2, k3, lane);

    float kmax = simd_max(max(max(abs(k0), abs(k1)), max(abs(k2), abs(k3))));
    float ksc = kmax * (1.0f / 127.0f);
    float ik = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
    k_dst[2u * i0]      = int8_t(clamp(rint(k0 * ik), -127.0f, 127.0f));
    k_dst[2u * i0 + 1u] = int8_t(clamp(rint(k1 * ik), -127.0f, 127.0f));
    k_dst[2u * i1]      = int8_t(clamp(rint(k2 * ik), -127.0f, 127.0f));
    k_dst[2u * i1 + 1u] = int8_t(clamp(rint(k3 * ik), -127.0f, 127.0f));
    if (lane == 0u) k_sc[sc_idx] = ksc;

    float v0 = float(v_src[2u * i0]), v1 = float(v_src[2u * i0 + 1u]);
    float v2 = float(v_src[2u * i1]), v3 = float(v_src[2u * i1 + 1u]);
    if (p.h128_mode >= 2u) ergo_fwht128_strided(v0, v1, v2, v3, lane);

    float vmax = simd_max(max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
    float vsc = vmax * (1.0f / 127.0f);
    float iv = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
    v_dst[2u * i0]      = int8_t(clamp(rint(v0 * iv), -127.0f, 127.0f));
    v_dst[2u * i0 + 1u] = int8_t(clamp(rint(v1 * iv), -127.0f, 127.0f));
    v_dst[2u * i1]      = int8_t(clamp(rint(v2 * iv), -127.0f, 127.0f));
    v_dst[2u * i1 + 1u] = int8_t(clamp(rint(v3 * iv), -127.0f, 127.0f));
    if (lane == 0u) v_sc[sc_idx] = vsc;
}

// Head-Major BF16 Split-K GQA-8 (small-ctx decode / non-NAX fallback, exact tree masks)
template <uint MAX_R>
kernel void ergo_flash_attn_gqa8_split_hm_bf16_kernel(
    const device bfloat* q_in    [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device uint* seq_lens  [[buffer(3)]],
    device float* part_o         [[buffer(4)]],
    device float* part_ml        [[buffer(5)]],
    constant ErgoGlobalSplitParams& p [[buffer(6)]],
    const device uint4* tree_masks    [[buffer(7)]],
    uint3 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint kv_head = grp.x, sp = grp.y, row0 = grp.z * MAX_R;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || row0 >= p.rows) return;
    uint n_r = min(MAX_R, p.rows - row0);
    uint head = kv_head * 8u + uint(sg);
    uint d0 = uint(lane) * 4u;

    uint sl[MAX_R], tmask[MAX_R];
    float4 q4[MAX_R], acc[MAX_R];
    float m_val[MAX_R], l_val[MAX_R];
    uint max_sl = 0u, min_sl = 0xFFFFFFFFu;
    ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
        if (r < n_r) {
            uint row = row0 + r;
            uint s_len = seq_lens[row];
            sl[r] = s_len;
            tmask[r] = (p.tree_base_pos != 0xFFFFFFFFu) ? tree_masks[row].x : 0xFFFFFFFFu;
            max_sl = max(max_sl, s_len);
            min_sl = min(min_sl, s_len);
            q4[r] = float4(*(const device vec<bfloat, 4>*)(q_in + (ulong(row) * p.num_heads + head) * 128ul + d0)) * (p.scale * 1.4426950408889634f);
        } else {
            sl[r] = 0u; tmask[r] = 0u; q4[r] = float4(0.0f);
        }
        m_val[r] = -INFINITY; l_val[r] = 0.0f; acc[r] = float4(0.0f);
    }

    uint per_sp = (max_sl + p.split_k - 1u) / p.split_k;
    uint t0 = sp * per_sp, t1 = min(t0 + per_sp, max_sl);
    if (t0 >= t1) {
        if (lane == 0u) {
            ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
                if (r < n_r) {
                    ulong ml_idx = ((ulong(row0 + r) * p.num_heads + head) * p.split_k + sp) * 2ul;
                    part_ml[ml_idx] = -INFINITY; part_ml[ml_idx + 1ul] = 0.0f;
                }
            }
        }
        return;
    }

    ulong hbase = ulong(kv_head) * ulong(p.max_ctx) * 128ul + d0;
    const device bfloat* kp = k_cache + hbase;
    const device bfloat* vp = v_cache + hbase;
    bool all_unmasked = (t1 <= min_sl) && (p.tree_base_pos == 0xFFFFFFFFu || t1 <= p.tree_base_pos);
    for (uint t = t0; t < t1; ++t) {
        ulong off = ulong(t) * 128ul;
        float4 k4 = float4(*(const device vec<bfloat, 4>*)(kp + off));
        float4 v4 = float4(*(const device vec<bfloat, 4>*)(vp + off));
        ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
            if (r < n_r) {
                bool valid = all_unmasked || ((t < sl[r]) && (t < p.tree_base_pos || (((tmask[r] >> (t - p.tree_base_pos)) & 1u) != 0u)));
                if (valid) {
                    float score = simd_sum(dot(q4[r], k4));
                    float nm = max(m_val[r], score);
                    float alpha = (m_val[r] == -INFINITY) ? 0.0f : exp2(m_val[r] - nm);
                    float w = exp2(score - nm);
                    acc[r] = fma(v4, float4(w), acc[r] * alpha);
                    l_val[r] = fma(l_val[r], alpha, w);
                    m_val[r] = nm;
                }
            }
        }
    }
    ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
        if (r < n_r) {
            ulong out_h = (ulong(row0 + r) * p.num_heads + head) * p.split_k + sp;
            *(device float4*)(part_o + out_h * 128ul + d0) = acc[r];
            if (lane == 0u) {
                part_ml[out_h * 2ul] = (m_val[r] == -INFINITY) ? -INFINITY : (m_val[r] * 0.6931471805599453f);
                part_ml[out_h * 2ul + 1ul] = l_val[r];
            }
        }
    }
}
template [[host_name("ergo_flash_attn_gqa8_split_hm_bf16")]]    kernel void ergo_flash_attn_gqa8_split_hm_bf16_kernel<1u>(const device bfloat*, const device bfloat*, const device bfloat*, const device uint*, device float*, device float*, constant ErgoGlobalSplitParams&, const device uint4*, uint3, ushort, ushort);
template [[host_name("ergo_flash_attn_gqa8_split_hm_bf16_r4")]] kernel void ergo_flash_attn_gqa8_split_hm_bf16_kernel<4u>(const device bfloat*, const device bfloat*, const device bfloat*, const device uint*, device float*, device float*, constant ErgoGlobalSplitParams&, const device uint4*, uint3, ushort, ushort);

// Head-Major INT8 Split-K GQA-8 (small-ctx decode / non-NAX fallback, exact tree masks)
template <uint MAX_R>
kernel void ergo_flash_attn_gqa8_split_hm_i8_kernel(
    const device bfloat* q_in    [[buffer(0)]],
    const device int8_t* k_cache [[buffer(1)]],
    const device int8_t* v_cache [[buffer(2)]],
    const device float*  k_sc    [[buffer(3)]],
    const device float*  v_sc    [[buffer(4)]],
    const device uint* seq_lens  [[buffer(5)]],
    device float* part_o         [[buffer(6)]],
    device float* part_ml        [[buffer(7)]],
    constant ErgoGlobalSplitParams& p [[buffer(8)]],
    const device uint4* tree_masks    [[buffer(9)]],
    uint3 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint kv_head = grp.x, sp = grp.y, row0 = grp.z * MAX_R;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || row0 >= p.rows) return;
    uint n_r = min(MAX_R, p.rows - row0);
    uint head = kv_head * 8u + uint(sg);
    uint d0 = uint(lane) * 4u;

    uint sl[MAX_R], tmask[MAX_R];
    float4 q4[MAX_R], acc[MAX_R];
    float m_val[MAX_R], l_val[MAX_R];
    uint max_sl = 0u, min_sl = 0xFFFFFFFFu;
    ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
        if (r < n_r) {
            uint row = row0 + r;
            uint s_len = seq_lens[row];
            sl[r] = s_len;
            tmask[r] = (p.tree_base_pos != 0xFFFFFFFFu) ? tree_masks[row].x : 0xFFFFFFFFu;
            max_sl = max(max_sl, s_len);
            min_sl = min(min_sl, s_len);
            q4[r] = float4(*(const device vec<bfloat, 4>*)(q_in + (ulong(row) * p.num_heads + head) * 128ul + d0)) * (p.scale * 1.4426950408889634f);
        } else {
            sl[r] = 0u; tmask[r] = 0u; q4[r] = float4(0.0f);
        }
        m_val[r] = -INFINITY; l_val[r] = 0.0f; acc[r] = float4(0.0f);
    }

    uint per_sp = (max_sl + p.split_k - 1u) / p.split_k;
    uint t0 = sp * per_sp, t1 = min(t0 + per_sp, max_sl);
    if (t0 >= t1) {
        if (lane == 0u) {
            ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
                if (r < n_r) {
                    ulong ml_idx = ((ulong(row0 + r) * p.num_heads + head) * p.split_k + sp) * 2ul;
                    part_ml[ml_idx] = -INFINITY; part_ml[ml_idx + 1ul] = 0.0f;
                }
            }
        }
        return;
    }

    ulong hbase = ulong(kv_head) * ulong(p.max_ctx);
    const device int8_t* kp = k_cache + hbase * 128ul + d0;
    const device int8_t* vp = v_cache + hbase * 128ul + d0;
    const device float* ksp = k_sc + hbase;
    const device float* vsp = v_sc + hbase;
    bool all_unmasked = (t1 <= min_sl) && (p.tree_base_pos == 0xFFFFFFFFu || t1 <= p.tree_base_pos);
    for (uint t = t0; t < t1; ++t) {
        ulong off = ulong(t) * 128ul;
        float4 k4 = float4(*(const device char4*)(kp + off));
        float4 v4 = float4(*(const device char4*)(vp + off));
        float ks = ksp[t], vs = vsp[t];
        ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
            if (r < n_r) {
                bool valid = all_unmasked || ((t < sl[r]) && (t < p.tree_base_pos || (((tmask[r] >> (t - p.tree_base_pos)) & 1u) != 0u)));
                if (valid) {
                    float score = simd_sum(dot(q4[r], k4)) * ks;
                    float nm = max(m_val[r], score);
                    float alpha = (m_val[r] == -INFINITY) ? 0.0f : exp2(m_val[r] - nm);
                    float w = exp2(score - nm);
                    acc[r] = fma(v4, float4(w * vs), acc[r] * alpha);
                    l_val[r] = fma(l_val[r], alpha, w);
                    m_val[r] = nm;
                }
            }
        }
    }
    ERGO_UNROLL for (uint r = 0u; r < MAX_R; ++r) {
        if (r < n_r) {
            ulong out_h = (ulong(row0 + r) * p.num_heads + head) * p.split_k + sp;
            *(device float4*)(part_o + out_h * 128ul + d0) = acc[r];
            if (lane == 0u) {
                part_ml[out_h * 2ul] = (m_val[r] == -INFINITY) ? -INFINITY : (m_val[r] * 0.6931471805599453f);
                part_ml[out_h * 2ul + 1ul] = l_val[r];
            }
        }
    }
}
template [[host_name("ergo_flash_attn_gqa8_split_hm_i8")]]    kernel void ergo_flash_attn_gqa8_split_hm_i8_kernel<1u>(const device bfloat*, const device int8_t*, const device int8_t*, const device float*, const device float*, const device uint*, device float*, device float*, constant ErgoGlobalSplitParams&, const device uint4*, uint3, ushort, ushort);
template [[host_name("ergo_flash_attn_gqa8_split_hm_i8_r4")]] kernel void ergo_flash_attn_gqa8_split_hm_i8_kernel<4u>(const device bfloat*, const device int8_t*, const device int8_t*, const device float*, const device float*, const device uint*, device float*, device float*, constant ErgoGlobalSplitParams&, const device uint4*, uint3, ushort, ushort);

// Global Head-Major Split-K Merge (supports split_k up to 128 + optional register H_128 un-rotation on V!)
kernel void ergo_flash_attn_merge_hm(
    const device float* part_o   [[buffer(0)]],
    const device float* part_ml  [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant ErgoGlobalSplitParams& p [[buffer(3)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint head = grp.x;
    uint row = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;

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
    if (p.h128_v != 0u) ergo_fwht128_contig(acc, lane);
    *(device vec<bfloat, 4>*)(out + head_idx * 128ul + d0) = vec<bfloat, 4>(acc);
}

// Non-NAX Head-Major BF16 Global Reference Fallback
kernel void ergo_flash_attn_hm_bf16(
    const device bfloat* q_in    [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device uint* seq_lens  [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    constant ErgoGlobalSplitParams& p [[buffer(5)]],
    uint2 grp                    [[threadgroup_position_in_grid]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint head = grp.x, row = grp.y;
    if (head >= p.num_heads || row >= p.rows) return;
    uint kv_head = head / (p.num_heads / p.num_kv_heads);
    const device bfloat* q_ptr = q_in + (ulong(row) * p.num_heads + head) * 128ul;
    float q0 = float(q_ptr[lane]) * p.scale;
    float q1 = float(q_ptr[32u + lane]) * p.scale;
    float q2 = float(q_ptr[64u + lane]) * p.scale;
    float q3 = float(q_ptr[96u + lane]) * p.scale;
    float m_val = -INFINITY, l_val = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    ulong hbase = ulong(kv_head) * ulong(p.max_ctx) * 128ul;
    uint total_seq = seq_lens[row];
    for (uint t = uint(sg); t < total_seq; t += 4u) {
        const device bfloat* kp = k_cache + hbase + ulong(t) * 128ul;
        const device bfloat* vp = v_cache + hbase + ulong(t) * 128ul;
        float score = simd_sum(fma(q0, float(kp[lane]), fma(q1, float(kp[32u + lane]), fma(q2, float(kp[64u + lane]), q3 * float(kp[96u + lane])))));
        float nm = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - nm);
        float prob = exp(score - nm);
        l_val = fma(l_val, alpha, prob); m_val = nm;
        a0 = fma(a0, alpha, prob * float(vp[lane]));
        a1 = fma(a1, alpha, prob * float(vp[32u + lane]));
        a2 = fma(a2, alpha, prob * float(vp[64u + lane]));
        a3 = fma(a3, alpha, prob * float(vp[96u + lane]));
    }
    threadgroup float tg_m[4], tg_l[4], tg_acc[4][128];
    if (lane == 0u) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
    tg_acc[sg][lane] = a0; tg_acc[sg][32u + lane] = a1; tg_acc[sg][64u + lane] = a2; tg_acc[sg][96u + lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float w0 = (tg_l[0] > 0.0f) ? exp(tg_m[0] - gm) : 0.0f;
        float w1 = (tg_l[1] > 0.0f) ? exp(tg_m[1] - gm) : 0.0f;
        float w2 = (tg_l[2] > 0.0f) ? exp(tg_m[2] - gm) : 0.0f;
        float w3 = (tg_l[3] > 0.0f) ? exp(tg_m[3] - gm) : 0.0f;
        float gl = tg_l[0] * w0 + tg_l[1] * w1 + tg_l[2] * w2 + tg_l[3] * w3;
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device bfloat* op = out + (ulong(row) * p.num_heads + head) * 128ul;
        op[lane]       = bfloat((tg_acc[0][lane]       * w0 + tg_acc[1][lane]       * w1 + tg_acc[2][lane]       * w2 + tg_acc[3][lane]       * w3) * inv);
        op[32u + lane] = bfloat((tg_acc[0][32u + lane] * w0 + tg_acc[1][32u + lane] * w1 + tg_acc[2][32u + lane] * w2 + tg_acc[3][32u + lane] * w3) * inv);
        op[64u + lane] = bfloat((tg_acc[0][64u + lane] * w0 + tg_acc[1][64u + lane] * w1 + tg_acc[2][64u + lane] * w2 + tg_acc[3][64u + lane] * w3) * inv);
        op[96u + lane] = bfloat((tg_acc[0][96u + lane] * w0 + tg_acc[1][96u + lane] * w1 + tg_acc[2][96u + lane] * w2 + tg_acc[3][96u + lane] * w3) * inv);
    }
}

// ============================================================================
// Multi-Stream Concurrent Ergo Attention Kernels (B = 1..16 Concurrent Streams!)
// Supports BOTH independent concurrent /v1/chat/completions slots (prefix_len=0)
// AND zero-copy shared-prefix /v1/stream-parallel forks (prefix_len > 0)!
// ============================================================================

struct ErgoBatchedLocalAttnParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  ring_size;
    uint  sliding_window;
    uint  split_k;
    float scale;
    uint  pad;
};

struct ErgoBatchedGlobalAttnParams {
    uint  rows;
    uint  num_heads;
    uint  num_kv_heads;
    uint  max_ctx;
    uint  prefix_len;
    uint  split_k;
    float scale;
    uint  pad;
};

// Local sliding-window GQA-8 Split-K Flash Attention for independent multi-stream batches.
// Each row r owns local ring [stream_bases[r] .. stream_bases[r] + ring_size) and attends to
// logical positions t in [max(0, seq_lens[r] - sliding_window) .. seq_lens[r]).
// Grid: (num_kv_heads=8, split_k, rows), TG: (256, 1, 1) [8 SGs = 8 Q heads per KV head!]
kernel void ergo_flash_attn_local_batched(
    const device bfloat* q_in           [[buffer(0)]],
    const device bfloat* k_cache        [[buffer(1)]],
    const device bfloat* v_cache        [[buffer(2)]],
    const device uint* seq_lens         [[buffer(3)]],
    const device uint* stream_bases     [[buffer(4)]],
    device float* part_o                [[buffer(5)]],
    device float* part_ml               [[buffer(6)]],
    constant ErgoBatchedLocalAttnParams& p [[buffer(7)]],
    uint3 grp                           [[threadgroup_position_in_grid]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint kv_head = grp.x;
    uint sp = grp.y;
    uint row = grp.z;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || row >= p.rows) return;

    uint head = kv_head * 8u + uint(sg);
    uint d0 = uint(lane) * 4u;
    uint s_len = seq_lens[row];
    uint sw = (p.sliding_window != 0u && s_len > p.sliding_window) ? (s_len - p.sliding_window) : 0u;
    uint active = (s_len > sw) ? (s_len - sw) : 0u;
    uint per_sp = (active + p.split_k - 1u) / p.split_k;
    uint t0 = sw + sp * per_sp;
    uint t1 = min(t0 + per_sp, s_len);

    ulong out_h = (ulong(row) * p.num_heads + head) * p.split_k + sp;
    if (t0 >= t1) {
        if (lane == 0u) {
            part_ml[out_h * 2ul] = -INFINITY;
            part_ml[out_h * 2ul + 1ul] = 0.0f;
        }
        return;
    }

    float4 q4 = float4(*(const device vec<bfloat, 4>*)(q_in + (ulong(row) * p.num_heads + head) * 128ul + d0)) * (p.scale * 1.4426950408889634f);
    ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    ulong kh_off = ulong(kv_head) * 128ul + d0;
    uint sbase = stream_bases[row];

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = t0; t < t1; ++t) {
        uint slot = sbase + ((p.ring_size != 0u) ? (t % p.ring_size) : t);
        ulong off = ulong(slot) * kv_stride + kh_off;
        float4 k4 = float4(*(const device vec<bfloat, 4>*)(k_cache + off));
        float4 v4 = float4(*(const device vec<bfloat, 4>*)(v_cache + off));
        float score = simd_sum(dot(q4, k4));
        float nm = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp2(m_val - nm);
        float w = exp2(score - nm);
        acc = fma(v4, float4(w), acc * alpha);
        l_val = fma(l_val, alpha, w);
        m_val = nm;
    }

    *(device float4*)(part_o + out_h * 128ul + d0) = acc;
    if (lane == 0u) {
        part_ml[out_h * 2ul] = (m_val == -INFINITY) ? -INFINITY : (m_val * 0.6931471805599453f);
        part_ml[out_h * 2ul + 1ul] = l_val;
    }
}

// Global Head-Major BF16 GQA-8 Split-K Flash Attention for multi-stream batches.
// Logical context for row r = [0 .. prefix_len) (zero-copy shared) + [stream_bases[r] .. stream_bases[r] + suffix_lens[r]).
// Grid: (num_kv_heads=8, split_k, rows), TG: (256, 1, 1) [8 SGs = 8 Q heads!]
kernel void ergo_flash_attn_global_hm_batched_bf16(
    const device bfloat* q_in           [[buffer(0)]],
    const device bfloat* k_cache        [[buffer(1)]],
    const device bfloat* v_cache        [[buffer(2)]],
    const device uint* suffix_lens      [[buffer(3)]],
    const device uint* stream_bases     [[buffer(4)]],
    device float* part_o                [[buffer(5)]],
    device float* part_ml               [[buffer(6)]],
    constant ErgoBatchedGlobalAttnParams& p [[buffer(7)]],
    uint3 grp                           [[threadgroup_position_in_grid]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint kv_head = grp.x;
    uint sp = grp.y;
    uint row = grp.z;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || row >= p.rows) return;

    uint head = kv_head * 8u + uint(sg);
    uint d0 = uint(lane) * 4u;
    uint total = p.prefix_len + suffix_lens[row];
    uint per_sp = (total + p.split_k - 1u) / p.split_k;
    uint t0 = sp * per_sp;
    uint t1 = min(t0 + per_sp, total);

    ulong out_h = (ulong(row) * p.num_heads + head) * p.split_k + sp;
    if (t0 >= t1) {
        if (lane == 0u) {
            part_ml[out_h * 2ul] = -INFINITY;
            part_ml[out_h * 2ul + 1ul] = 0.0f;
        }
        return;
    }

    float4 q4 = float4(*(const device vec<bfloat, 4>*)(q_in + (ulong(row) * p.num_heads + head) * 128ul + d0)) * (p.scale * 1.4426950408889634f);
    ulong hbase = ulong(kv_head) * ulong(p.max_ctx) * 128ul + d0;
    const device bfloat* kp = k_cache + hbase;
    const device bfloat* vp = v_cache + hbase;
    uint sbase = stream_bases[row];

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = t0; t < t1; ++t) {
        uint phys = (t < p.prefix_len) ? t : (sbase + (t - p.prefix_len));
        ulong off = ulong(phys) * 128ul;
        float4 k4 = float4(*(const device vec<bfloat, 4>*)(kp + off));
        float4 v4 = float4(*(const device vec<bfloat, 4>*)(vp + off));
        float score = simd_sum(dot(q4, k4));
        float nm = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp2(m_val - nm);
        float w = exp2(score - nm);
        acc = fma(v4, float4(w), acc * alpha);
        l_val = fma(l_val, alpha, w);
        m_val = nm;
    }

    *(device float4*)(part_o + out_h * 128ul + d0) = acc;
    if (lane == 0u) {
        part_ml[out_h * 2ul] = (m_val == -INFINITY) ? -INFINITY : (m_val * 0.6931471805599453f);
        part_ml[out_h * 2ul + 1ul] = l_val;
    }
}

// Global Head-Major INT8 GQA-8 Split-K Flash Attention for multi-stream batches.
// Grid: (num_kv_heads=8, split_k, rows), TG: (256, 1, 1) [8 SGs = 8 Q heads!]
kernel void ergo_flash_attn_global_hm_batched_i8(
    const device bfloat* q_in           [[buffer(0)]],
    const device int8_t* k_cache        [[buffer(1)]],
    const device int8_t* v_cache        [[buffer(2)]],
    const device float*  k_sc           [[buffer(3)]],
    const device float*  v_sc           [[buffer(4)]],
    const device uint* suffix_lens      [[buffer(5)]],
    const device uint* stream_bases     [[buffer(6)]],
    device float* part_o                [[buffer(7)]],
    device float* part_ml               [[buffer(8)]],
    constant ErgoBatchedGlobalAttnParams& p [[buffer(9)]],
    uint3 grp                           [[threadgroup_position_in_grid]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint kv_head = grp.x;
    uint sp = grp.y;
    uint row = grp.z;
    if (kv_head >= p.num_kv_heads || sp >= p.split_k || row >= p.rows) return;

    uint head = kv_head * 8u + uint(sg);
    uint d0 = uint(lane) * 4u;
    uint total = p.prefix_len + suffix_lens[row];
    uint per_sp = (total + p.split_k - 1u) / p.split_k;
    uint t0 = sp * per_sp;
    uint t1 = min(t0 + per_sp, total);

    ulong out_h = (ulong(row) * p.num_heads + head) * p.split_k + sp;
    if (t0 >= t1) {
        if (lane == 0u) {
            part_ml[out_h * 2ul] = -INFINITY;
            part_ml[out_h * 2ul + 1ul] = 0.0f;
        }
        return;
    }

    float4 q4 = float4(*(const device vec<bfloat, 4>*)(q_in + (ulong(row) * p.num_heads + head) * 128ul + d0)) * (p.scale * 1.4426950408889634f);
    ulong hbase = ulong(kv_head) * ulong(p.max_ctx);
    const device int8_t* kp = k_cache + hbase * 128ul + d0;
    const device int8_t* vp = v_cache + hbase * 128ul + d0;
    const device float* ksp = k_sc + hbase;
    const device float* vsp = v_sc + hbase;
    uint sbase = stream_bases[row];

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = t0; t < t1; ++t) {
        uint phys = (t < p.prefix_len) ? t : (sbase + (t - p.prefix_len));
        ulong off = ulong(phys) * 128ul;
        float4 k4 = float4(*(const device char4*)(kp + off));
        float4 v4 = float4(*(const device char4*)(vp + off));
        float ks = ksp[phys], vs = vsp[phys];
        float score = simd_sum(dot(q4, k4)) * ks;
        float nm = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp2(m_val - nm);
        float w = exp2(score - nm);
        acc = fma(v4, float4(w * vs), acc * alpha);
        l_val = fma(l_val, alpha, w);
        m_val = nm;
    }

    *(device float4*)(part_o + out_h * 128ul + d0) = acc;
    if (lane == 0u) {
        part_ml[out_h * 2ul] = (m_val == -INFINITY) ? -INFINITY : (m_val * 0.6931471805599453f);
        part_ml[out_h * 2ul + 1ul] = l_val;
    }
}
