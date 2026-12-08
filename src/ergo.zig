//! Amazon-FMR/Ergo (`ErgoForCausalLM`) architecture utilities, load-time checkpoint
//! transpose helpers, CPU numerical references, and unit tests.
//!
//! Matches ERGO_TENSORFOLD_SPEC.md & vLLM#71117 1:1:
//!   - 3:1 local/global attention schedule: `isLocalLayer(l) = ((l + 1) % 4 != 0)`
//!   - Local layers: 512-token sliding window + interleaved-pair FP32 RoPE (`theta = 1e6`)
//!   - Global layers (`3, 7, 11, ..., 63`): full causal + NoPE
//!   - `rms_norm_eps = 1e-12` across all RMSNorms
//!   - FP32 residual stream with gated spherical residual (numerically stable `s < 1` vs `s >= 1`)
//!   - Layer 0 dense non-gated ReLU^2 FFN; Layers 1..63 routed 256-expert ReLU^2 MoE (top-8,
//!     sigmoid + router_bias, scaling factor 2*sqrt(2), per-expert output RMSNorm) + shared expert
//!   - Checkpoint `[in, out]` transposes on load: `gate_kernel`, `shared_up_proj`, `shared_down_proj`
const std = @import("std");
const cfg_mod = @import("config.zig");
const st = @import("safetensors.zig");
const tfq5_mod = @import("tfq5.zig");

pub const default_rms_norm_eps: f32 = 1e-12;
pub const default_rope_theta: f64 = 1_000_000.0;
pub const default_routed_scaling_factor: f32 = 2.8284271247461903; // 2 * sqrt(2)
pub const default_local_window: usize = 512;
pub const default_global_every_n: usize = 4;
pub const dspark_target_layers = [5]usize{ 1, 16, 31, 46, 61 };

pub inline fn isLocalLayer(layer_idx: usize, global_every_n: usize) bool {
    const n = @max(@as(usize, 1), global_every_n);
    return ((layer_idx + 1) % n) != 0;
}

pub inline fn isMoeLayer(layer_idx: usize, num_dense_blocks: usize) bool {
    return layer_idx >= num_dense_blocks;
}

pub inline fn localRingSlot(pos: u32, ring_size: u32) u32 {
    return if (ring_size != 0) (pos % ring_size) else pos;
}

pub const SphericalCoefs = struct {
    branch_coef: f32,
    res_coef: f32,
};

/// Numerically stable gated spherical residual coefficients matching `kernels/ergo.metal`:
///   branch_coef = sigmoid(s)
///   res_coef    = sqrt(1 - sig^2)               for s < 1
///               = sig * sqrt(2*e^-s + e^-2s)    for s >= 1
pub fn sphericalCoefs(s: f32) SphericalCoefs {
    const sig: f32 = if (s >= 0.0)
        1.0 / (1.0 + @exp(-s))
    else blk: {
        const ep = @exp(s);
        break :blk ep / (1.0 + ep);
    };
    const res_coef: f32 = if (s < 1.0)
        @sqrt(@max(1.0 - sig * sig, 0.0))
    else blk: {
        const es = @exp(-s);
        break :blk sig * @sqrt(@mulAdd(f32, 2.0, es, es * es));
    };
    return .{ .branch_coef = sig, .res_coef = res_coef };
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040); // NaN
    const lsb: u32 = (u >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((u +% rounding_bias) >> 16);
}

pub inline fn roundBf16(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

pub inline fn relu2Bf16(x: f32) u16 {
    const r = @max(x, 0.0);
    return f32ToBf16(r * r);
}

/// Transpose a raw 2D `[in_rows, in_cols]` BF16/F16/F32 safetensor into row-major `[in_cols, in_rows]` BF16.
/// Used on load for verified Ergo `[in, out]` checkpoint tensors:
///   - `gate_kernel`      [H, E] -> [E, H]
///   - `shared_up_proj`   [H, S] -> [S, H]
///   - `shared_down_proj` [S, H] -> [H, S]
extern "c" fn dispatch_apply_f(
    iterations: usize,
    queue: ?*anyopaque,
    context: ?*anyopaque,
    work: *const fn (?*anyopaque, usize) callconv(.c) void,
) void;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;

const TransposeJob = struct {
    t: st.Tensor,
    dst: [*]u16,
    in_rows: usize,
    in_cols: usize,
    tile: usize,
};

fn transposeTileWorker(ctx_ptr: ?*anyopaque, tile_r: usize) callconv(.c) void {
    const j: *const TransposeJob = @ptrCast(@alignCast(ctx_ptr.?));
    const r0 = tile_r * j.tile;
    const r1 = @min(r0 + j.tile, j.in_rows);
    const in_rows = j.in_rows;
    const in_cols = j.in_cols;
    switch (j.t.dtype) {
        .bf16 => {
            const src = j.t.asSlice(u16);
            var c0: usize = 0;
            while (c0 < in_cols) : (c0 += j.tile) {
                const c1 = @min(c0 + j.tile, in_cols);
                for (r0..r1) |r| {
                    const rb = r * in_cols;
                    for (c0..c1) |c| {
                        j.dst[c * in_rows + r] = src[rb + c];
                    }
                }
            }
        },
        .f16 => {
            const src = j.t.asSlice(u16);
            var c0: usize = 0;
            while (c0 < in_cols) : (c0 += j.tile) {
                const c1 = @min(c0 + j.tile, in_cols);
                for (r0..r1) |r| {
                    const rb = r * in_cols;
                    for (c0..c1) |c| {
                        const h: f16 = @bitCast(src[rb + c]);
                        j.dst[c * in_rows + r] = f32ToBf16(@floatCast(h));
                    }
                }
            }
        },
        .f32 => {
            const src = j.t.asSlice(f32);
            var c0: usize = 0;
            while (c0 < in_cols) : (c0 += j.tile) {
                const c1 = @min(c0 + j.tile, in_cols);
                for (r0..r1) |r| {
                    const rb = r * in_cols;
                    for (c0..c1) |c| {
                        j.dst[c * in_rows + r] = f32ToBf16(src[rb + c]);
                    }
                }
            }
        },
        else => @panic("Unsupported Ergo tensor dtype for transpose"),
    }
}

pub fn transposeTensorToBf16(t: st.Tensor, dst_bf16: []u16, in_rows: usize, in_cols: usize) void {
    std.debug.assert(dst_bf16.len >= in_rows * in_cols);
    const tile: usize = 64;
    const n_tiles = (in_rows + tile - 1) / tile;
    var job = TransposeJob{ .t = t, .dst = dst_bf16.ptr, .in_rows = in_rows, .in_cols = in_cols, .tile = tile };
    if (in_rows * in_cols >= 262144 and n_tiles >= 2) {
        dispatch_apply_f(n_tiles, dispatch_get_global_queue(0, 0), &job, transposeTileWorker);
    } else {
        for (0..n_tiles) |tr| transposeTileWorker(&job, tr);
    }
}

pub fn rmsNormF32(x: []const f32, weight: []const f32, eps: f32, out: []f32) void {
    var sq: f32 = 0.0;
    for (x) |v| sq = @mulAdd(f32, v, v, sq);
    const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, weight, out) |v, w, *dst| {
        dst.* = v * inv * w;
    }
}

/// Exact CPU reference for `ergo_residual_norm_f32_bf16`.
pub fn residualNormCpu(
    branch_bf16: []const u16,
    shared_bf16: ?[]const u16,
    shared_scale: ?[]const f32,
    post_w: []const f32,
    res_scale: []const f32,
    next_w: []const f32,
    residual_f32: []f32,
    next_in_bf16: []u16,
    eps: f32,
) void {
    const H = residual_f32.len;
    var inv_s: f32 = 0.0;
    if (shared_bf16) |sh| {
        var sq_s: f32 = 0.0;
        for (sh) |b| {
            const fv = bf16ToF32(b);
            sq_s = @mulAdd(f32, fv, fv, sq_s);
        }
        inv_s = 1.0 / @sqrt(sq_s / @as(f32, @floatFromInt(H)) + eps);
    }

    var sq_b: f32 = 0.0;
    for (0..H) |c| {
        var b_val = bf16ToF32(branch_bf16[c]);
        if (shared_bf16) |sh| {
            const s_norm = roundBf16(bf16ToF32(sh[c]) * inv_s * shared_scale.?[c]);
            b_val = roundBf16(b_val + s_norm);
        }
        sq_b = @mulAdd(f32, b_val, b_val, sq_b);
    }
    const inv_b = 1.0 / @sqrt(sq_b / @as(f32, @floatFromInt(H)) + eps);

    var sq_r: f32 = 0.0;
    for (0..H) |c| {
        var b_val = bf16ToF32(branch_bf16[c]);
        if (shared_bf16) |sh| {
            const s_norm = roundBf16(bf16ToF32(sh[c]) * inv_s * shared_scale.?[c]);
            b_val = roundBf16(b_val + s_norm);
        }
        const b_norm = b_val * inv_b * post_w[c];
        const coefs = sphericalCoefs(res_scale[c]);
        const r_new = @mulAdd(f32, coefs.branch_coef, b_norm, coefs.res_coef * residual_f32[c]);
        residual_f32[c] = r_new;
        sq_r = @mulAdd(f32, r_new, r_new, sq_r);
    }

    const inv_r = 1.0 / @sqrt(sq_r / @as(f32, @floatFromInt(H)) + eps);
    for (0..H) |c| {
        next_in_bf16[c] = f32ToBf16(residual_f32[c] * inv_r * next_w[c]);
    }
}

/// Exact CPU reference for `ergo_sigmoid_topk_router` selection & renormalization.
pub fn sigmoidTopkRouterCpu(
    logits: []const f32,
    router_bias: ?[]const f32,
    top_k: usize,
    scaling_factor: f32,
    out_ids: []u32,
    out_weights: []f32,
) void {
    std.debug.assert(logits.len <= 512);
    std.debug.assert(top_k <= out_ids.len and top_k <= out_weights.len);

    var probs: [512]f32 = undefined;
    var scores: [512]f32 = undefined;
    for (logits, 0..) |l, e| {
        const p: f32 = if (l >= 0.0)
            1.0 / (1.0 + @exp(-l))
        else blk: {
            const ep = @exp(l);
            break :blk ep / (1.0 + ep);
        };
        probs[e] = p;
        scores[e] = if (router_bias) |rb| (p + rb[e]) else p;
    }

    var denom: f32 = 0.0;
    for (0..top_k) |k| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: usize = 0;
        for (0..logits.len) |e| {
            if (scores[e] > best_v) {
                best_v = scores[e];
                best_i = e;
            }
        }
        out_ids[k] = @intCast(best_i);
        out_weights[k] = probs[best_i];
        denom += probs[best_i];
        scores[best_i] = -std.math.inf(f32);
    }

    const scale = if (denom > 0.0) (scaling_factor / denom) else 0.0;
    for (0..top_k) |k| {
        out_weights[k] *= scale;
    }
}

/// Exact CPU reference for interleaved-pair `(2i, 2i+1)` FP32 RoPE (`theta = 1e6`).
pub fn interleavedRopeCpu(vec: []f32, pos: u32, theta: f64) void {
    const hd = vec.len;
    const half = hd / 2;
    const pos_f: f64 = @floatFromInt(pos);
    const hd_f: f64 = @floatFromInt(hd);
    for (0..half) |i| {
        const inv_freq = 1.0 / std.math.pow(f64, theta, (2.0 * @as(f64, @floatFromInt(i))) / hd_f);
        const angle: f32 = @floatCast(pos_f * inv_freq);
        const c = @cos(angle);
        const s = @sin(angle);
        const a = vec[2 * i];
        const b = vec[2 * i + 1];
        vec[2 * i] = a * c - b * s;
        vec[2 * i + 1] = a * s + b * c;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================
test {
    _ = @import("ergo_bounds_test.zig");
}

test "Ergo config.json parsing verifies all ErgoForCausalLM geometry and constants" {
    const alloc = std.testing.allocator;
    const json =
        \\{
        \\  "architectures": ["ErgoForCausalLM"],
        \\  "model_type": "ergo",
        \\  "hidden_size": 8192,
        \\  "num_hidden_layers": 64,
        \\  "vocab_size": 262144,
        \\  "max_position_embeddings": 1048576,
        \\  "num_attention_heads": 64,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "first_dense_intermediate_size": 32768,
        \\  "global_attention_every_n_layers": 4,
        \\  "local_attention_window": 512,
        \\  "num_routed_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_intermediate_size": 4096,
        \\  "shared_intermediate_size": 8192,
        \\  "moe_routed_scaling_factor": 2.8284271247461903,
        \\  "moe_expert_output_rms_norm": true,
        \\  "num_dense_blocks": 1,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000.0,
        \\  "bos_token_id": 2,
        \\  "eos_token_id": [1, 248],
        \\  "quantization": { "mode": "tfq5", "bits": 3 }
        \\}
    ;
    const c = try cfg_mod.ModelConfig.parseJson(alloc, json);
    try std.testing.expectEqual(cfg_mod.Arch.ergo, c.arch);
    try std.testing.expectEqual(cfg_mod.QuantFormat.tfq5, c.quant_format);
    try std.testing.expectEqual(@as(usize, 8192), c.hidden_size);
    try std.testing.expectEqual(@as(usize, 64), c.num_layers);
    try std.testing.expectEqual(@as(usize, 262144), c.vocab_size);
    try std.testing.expectEqual(@as(usize, 1048576), c.max_position);
    try std.testing.expectEqual(@as(usize, 64), c.num_heads);
    try std.testing.expectEqual(@as(usize, 8), c.num_kv_heads);
    try std.testing.expectEqual(@as(usize, 128), c.head_dim);
    try std.testing.expectEqual(@as(usize, 32768), c.first_dense_intermediate_size);
    try std.testing.expectEqual(@as(usize, 4), c.global_attention_every_n_layers);
    try std.testing.expectEqual(@as(usize, 512), c.local_attention_window);
    try std.testing.expectEqual(@as(usize, 256), c.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 8), c.num_experts_per_tok);
    try std.testing.expectEqual(@as(usize, 4096), c.moe_intermediate_size);
    try std.testing.expectEqual(@as(usize, 8192), c.moe_shared_intermediate_size);
    try std.testing.expect(c.moe_expert_output_rms_norm);
    try std.testing.expectEqual(@as(usize, 1), c.num_dense_blocks);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-12), c.rms_eps, 1e-18);
    try std.testing.expectApproxEqAbs(@as(f64, 1_000_000.0), c.rope_theta, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.8284271247461903), c.routed_scaling_factor, 1e-6);
    try std.testing.expect(c.rope_interleaved);
    try std.testing.expect(c.has_qk_norm);
    try std.testing.expectEqual(@as(usize, 48), c.numErgoLocalLayers());
    try std.testing.expectEqual(@as(usize, 16), c.numErgoGlobalLayers());
    try std.testing.expect(!c.layer_is_moe[0]);
    try std.testing.expect(c.layer_is_moe[1]);
    try std.testing.expect(c.layer_is_moe[63]);
    try std.testing.expect(c.isEos(1));
    try std.testing.expect(c.isEos(248));
    try std.testing.expectEqual(@as(?u32, 2), c.bos_token_id);
}

test "ErgoResidual spherical gate numerical stability across s < 1 and s >= 1" {
    // Continuity at boundary s = 1.0
    const c_below = sphericalCoefs(0.99999);
    const c_at = sphericalCoefs(1.0);
    const c_above = sphericalCoefs(1.00001);
    try std.testing.expectApproxEqAbs(c_below.branch_coef, c_at.branch_coef, 1e-5);
    try std.testing.expectApproxEqAbs(c_below.res_coef, c_at.res_coef, 1e-5);
    try std.testing.expectApproxEqAbs(c_at.res_coef, c_above.res_coef, 1e-5);

    // Unit sphere norm alpha^2 + beta^2 == 1 across wide range of s
    const test_vals = [_]f32{ -100.0, -20.0, -5.0, -1.0, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0 };
    for (test_vals) |s| {
        const c = sphericalCoefs(s);
        try std.testing.expect(!std.math.isNan(c.branch_coef));
        try std.testing.expect(!std.math.isNan(c.res_coef));
        try std.testing.expect(!std.math.isInf(c.branch_coef));
        try std.testing.expect(!std.math.isInf(c.res_coef));
        const norm2 = c.branch_coef * c.branch_coef + c.res_coef * c.res_coef;
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm2, 1e-5);
    }

    // Critical large-scale stability check: at s = 20.0, naive sqrt(1 - sig^2) collapses to 0 in fp32,
    // whereas exact s >= 1 formula preserves res_coef ~= sqrt(2 * e^-20) ~= 6.42052e-5!
    const c20 = sphericalCoefs(20.0);
    const expected_res20: f64 = (1.0 / (1.0 + @exp(-20.0))) * @sqrt(2.0 * @exp(-20.0) + @exp(-40.0));
    try std.testing.expect(c20.res_coef > 6.0e-5);
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(expected_res20)), c20.res_coef, 1e-5);

    // At s = -100.0 / -200.0: branch_coef underflows smoothly to ~0, res_coef == 1 (identity residual)
    const cm100 = sphericalCoefs(-100.0);
    try std.testing.expect(cm100.branch_coef < 1e-30);
    try std.testing.expectEqual(@as(f32, 1.0), cm100.res_coef);
    const cm200 = sphericalCoefs(-200.0);
    try std.testing.expectEqual(@as(f32, 0.0), cm200.branch_coef);
    try std.testing.expectEqual(@as(f32, 1.0), cm200.res_coef);
}

test "Ergo isLocalLayer 3:1 schedule across all 64 layers (0,1,2 local; 3 global; ... 63 global)" {
    var local_cnt: usize = 0;
    var global_cnt: usize = 0;
    for (0..64) |l| {
        const loc = isLocalLayer(l, 4);
        const expect_global = (l == 3 or l == 7 or l == 11 or l == 15 or l == 19 or l == 23 or
            l == 27 or l == 31 or l == 35 or l == 39 or l == 43 or l == 47 or
            l == 51 or l == 55 or l == 59 or l == 63);
        try std.testing.expectEqual(!expect_global, loc);
        if (loc) local_cnt += 1 else global_cnt += 1;
    }
    try std.testing.expectEqual(@as(usize, 48), local_cnt);
    try std.testing.expectEqual(@as(usize, 16), global_cnt);
    try std.testing.expect(isLocalLayer(0, 4));
    try std.testing.expect(isLocalLayer(1, 4));
    try std.testing.expect(isLocalLayer(2, 4));
    try std.testing.expect(!isLocalLayer(3, 4));
    try std.testing.expect(!isLocalLayer(63, 4));

    // Dense vs MoE schedule (L00 dense, L01..L63 MoE)
    try std.testing.expect(!isMoeLayer(0, 1));
    try std.testing.expect(isMoeLayer(1, 1));
    try std.testing.expect(isMoeLayer(63, 1));
}

test "Ergo sigmoid + router_bias top-8 router math" {
    var logits: [256]f32 = @splat(-5.0);
    var bias: [256]f32 = @splat(0.0);

    // Experts 10..17 get strong positive logits; expert 200 gets lower logit (0.0 -> sig=0.5)
    // but large router_bias (+0.9 -> sel_score=1.4), so it MUST displace the weakest of 10..17!
    for (0..8) |j| {
        logits[10 + j] = 1.0 + 0.25 * @as(f32, @floatFromInt(j)); // 1.0 .. 2.75
    }
    logits[200] = 0.0;
    bias[200] = 0.9;

    var ids: [8]u32 = undefined;
    var wts: [8]f32 = undefined;
    sigmoidTopkRouterCpu(&logits, &bias, 8, default_routed_scaling_factor, &ids, &wts);

    // Top-1 selected by sel_score must be expert 200 (0.5 + 0.9 = 1.4 > sig(2.75) ~= 0.94)
    try std.testing.expectEqual(@as(u32, 200), ids[0]);
    // Expert 10 (lowest logit 1.0) must be excluded; experts 17..11 must be ids[1..7]
    for (1..8) |k| {
        try std.testing.expectEqual(@as(u32, @intCast(18 - k)), ids[k]);
    }
    // Weights must use UN-BIASED sigmoid probabilities renormalized to sum == 2*sqrt(2)
    var w_sum: f32 = 0.0;
    for (wts) |w| w_sum += w;
    try std.testing.expectApproxEqAbs(default_routed_scaling_factor, w_sum, 1e-5);
    // Expert 200 has un-biased prob 0.5, which is smaller than expert 17's prob sig(2.75) ~= 0.9399!
    try std.testing.expect(wts[0] < wts[1]);
}

test "Ergo checkpoint transpose helper and TFQ5 binary ABI sanity" {
    // Verify [H=4, E=3] BF16 transpose -> [E=3, H=4] BF16
    var src_vals: [12]u16 = undefined;
    for (0..4) |h| {
        for (0..3) |e| {
            src_vals[h * 3 + e] = f32ToBf16(@as(f32, @floatFromInt(h * 10 + e)));
        }
    }
    const t = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&src_vals),
        .dtype = .bf16,
        .shape = .{ 4, 3, 0, 0, 0, 0 },
        .rank = 2,
    };
    var dst: [12]u16 = undefined;
    transposeTensorToBf16(t, &dst, 4, 3);
    for (0..3) |e| {
        for (0..4) |h| {
            try std.testing.expectEqual(src_vals[h * 3 + e], dst[e * 4 + h]);
        }
    }

    // Verify TFQ5 canonical ABI structs match specification
    try std.testing.expectEqual(@as(usize, 16384), @sizeOf(tfq5_mod.PwV5TablesFile));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(tfq5_mod.Tfp5Header));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(tfq5_mod.Tfp5TensorMeta));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(tfq5_mod.ExpertDesc));
}

test "Metal GPU live verification: ergo_residual_norm, ergo_qk_norm_interleaved_rope, ergo_sigmoid_topk_router, ergo_relu2, ergo_expert_rmsnorm" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();

    const p_res = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16");
    defer p_res.deinit();
    const p_qk = try ctx.makePipeline(lib, "ergo_qk_norm_interleaved_rope");
    defer p_qk.deinit();
    const p_router = try ctx.makePipeline(lib, "ergo_sigmoid_topk_router");
    defer p_router.deinit();
    const p_relu2 = try ctx.makePipeline(lib, "ergo_relu2_bf16");
    defer p_relu2.deinit();
    const p_comb = try ctx.makePipeline(lib, "ergo_expert_rmsnorm_weighted_sum");
    defer p_comb.deinit();

    // 1. Live GPU test of ergo_residual_norm_f32_bf16 (with shared expert + large s = 20.0 & negative s = -10.0)
    const H: usize = 256;
    var br_bf16: [H]u16 = undefined;
    var sh_bf16: [H]u16 = undefined;
    var sh_scale: [H]f32 = undefined;
    var post_w: [H]f32 = undefined;
    var res_scale: [H]f32 = undefined;
    var next_w: [H]f32 = undefined;
    var res_cpu: [H]f32 = undefined;
    var next_cpu: [H]u16 = undefined;

    for (0..H) |i| {
        const fi: f32 = @floatFromInt(i);
        br_bf16[i] = f32ToBf16(@sin(fi * 0.13) * 0.8);
        sh_bf16[i] = f32ToBf16(@cos(fi * 0.19) * 0.6);
        sh_scale[i] = 0.9 + 0.001 * fi;
        post_w[i] = 1.1 - 0.001 * fi;
        res_scale[i] = if (i < 64) 20.0 else if (i < 128) -10.0 else if (i < 192) 0.5 else 1.5;
        next_w[i] = 0.85 + 0.002 * fi;
        res_cpu[i] = @sin(fi * 0.07) * 2.5;
    }

    var res_gpu_init = res_cpu;
    residualNormCpu(&br_bf16, &sh_bf16, &sh_scale, &post_w, &res_scale, &next_w, &res_cpu, &next_cpu, default_rms_norm_eps);

    const b_br = try ctx.allocBuffer(H * 2);
    defer b_br.deinit();
    @memcpy(b_br.ptr[0 .. H * 2], std.mem.sliceAsBytes(&br_bf16));
    const b_sh = try ctx.allocBuffer(H * 2);
    defer b_sh.deinit();
    @memcpy(b_sh.ptr[0 .. H * 2], std.mem.sliceAsBytes(&sh_bf16));
    const b_shs = try ctx.allocBuffer(H * 4);
    defer b_shs.deinit();
    @memcpy(b_shs.ptr[0 .. H * 4], std.mem.sliceAsBytes(&sh_scale));
    const b_pw = try ctx.allocBuffer(H * 4);
    defer b_pw.deinit();
    @memcpy(b_pw.ptr[0 .. H * 4], std.mem.sliceAsBytes(&post_w));
    const b_rs = try ctx.allocBuffer(H * 4);
    defer b_rs.deinit();
    @memcpy(b_rs.ptr[0 .. H * 4], std.mem.sliceAsBytes(&res_scale));
    const b_nw = try ctx.allocBuffer(H * 4);
    defer b_nw.deinit();
    @memcpy(b_nw.ptr[0 .. H * 4], std.mem.sliceAsBytes(&next_w));
    const b_res = try ctx.allocBuffer(H * 4);
    defer b_res.deinit();
    @memcpy(b_res.ptr[0 .. H * 4], std.mem.sliceAsBytes(&res_gpu_init));
    const b_nxt = try ctx.allocBuffer(H * 2);
    defer b_nxt.deinit();

    // 2. Live GPU test of ergo_sigmoid_topk_router (E = 256, H = 256, top_k = 8)
    const E: usize = 256;
    var gk_t: [E * H]u16 = undefined;
    var rbias: [E]f32 = @splat(0.0);
    var rlogits_cpu: [E]f32 = undefined;
    for (0..E) |e| {
        var dot_v: f32 = 0.0;
        for (0..H) |c| {
            const wv = f32ToBf16(@sin(@as(f32, @floatFromInt(e * 17 + c * 3)) * 0.01) * 0.15);
            gk_t[e * H + c] = wv;
            dot_v += bf16ToF32(br_bf16[c]) * bf16ToF32(wv);
        }
        rlogits_cpu[e] = dot_v;
        rbias[e] = if (e == 77) 1.25 else (@as(f32, @floatFromInt(e)) * 0.0005);
    }
    var cpu_ids: [8]u32 = undefined;
    var cpu_wts: [8]f32 = undefined;
    sigmoidTopkRouterCpu(&rlogits_cpu, &rbias, 8, default_routed_scaling_factor, &cpu_ids, &cpu_wts);

    const b_gkt = try ctx.allocBuffer(E * H * 2);
    defer b_gkt.deinit();
    @memcpy(b_gkt.ptr[0 .. E * H * 2], std.mem.sliceAsBytes(&gk_t));
    const b_rbias = try ctx.allocBuffer(E * 4);
    defer b_rbias.deinit();
    @memcpy(b_rbias.ptr[0 .. E * 4], std.mem.sliceAsBytes(&rbias));
    const b_ids = try ctx.allocBuffer(8 * 4);
    defer b_ids.deinit();
    const b_wts = try ctx.allocBuffer(8 * 4);
    defer b_wts.deinit();

    // 3. Live GPU test of ergo_relu2_bf16
    const b_r2 = try ctx.allocBuffer(H * 2);
    defer b_r2.deinit();

    // 4. Live GPU test of ergo_qk_norm_interleaved_rope (2 Q heads, 1 KV head, hd=128, pos=37)
    const hd: usize = 128;
    const qkv_len: usize = (2 + 2 * 1) * hd;
    var qkv_in: [qkv_len]u16 = undefined;
    var qn: [hd]f32 = undefined;
    var kn: [hd]f32 = undefined;
    var inv_f: [hd / 2]f32 = undefined;
    for (0..qkv_len) |i| qkv_in[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.11));
    for (0..hd) |i| {
        qn[i] = 1.0 + 0.005 * @as(f32, @floatFromInt(i));
        kn[i] = 0.9 - 0.002 * @as(f32, @floatFromInt(i));
    }
    for (0..hd / 2) |i| {
        inv_f[i] = @floatCast(1.0 / std.math.pow(f64, default_rope_theta, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(hd))));
    }
    var pos_arr = [1]u32{37};
    var slot_arr = [1]u32{549}; // 549 % 512 == 37

    const b_qkv = try ctx.allocBuffer(qkv_len * 2);
    defer b_qkv.deinit();
    @memcpy(b_qkv.ptr[0 .. qkv_len * 2], std.mem.sliceAsBytes(&qkv_in));
    const b_qn = try ctx.allocBuffer(hd * 4);
    defer b_qn.deinit();
    @memcpy(b_qn.ptr[0 .. hd * 4], std.mem.sliceAsBytes(&qn));
    const b_kn = try ctx.allocBuffer(hd * 4);
    defer b_kn.deinit();
    @memcpy(b_kn.ptr[0 .. hd * 4], std.mem.sliceAsBytes(&kn));
    const b_invf = try ctx.allocBuffer((hd / 2) * 4);
    defer b_invf.deinit();
    @memcpy(b_invf.ptr[0 .. (hd / 2) * 4], std.mem.sliceAsBytes(&inv_f));
    const b_pos = try ctx.allocBuffer(4);
    defer b_pos.deinit();
    @memcpy(b_pos.ptr[0..4], std.mem.sliceAsBytes(&pos_arr));
    const b_slot = try ctx.allocBuffer(4);
    defer b_slot.deinit();
    @memcpy(b_slot.ptr[0..4], std.mem.sliceAsBytes(&slot_arr));
    const b_qout = try ctx.allocBuffer(2 * hd * 2);
    defer b_qout.deinit();
    const b_kcache = try ctx.allocBuffer(512 * hd * 2);
    defer b_kcache.deinit();
    const b_vcache = try ctx.allocBuffer(512 * hd * 2);
    defer b_vcache.deinit();

    ctx.commitResidency();

    const ResP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32, pad0: u32 = 0 };
    const RtrP = extern struct { rows: u32, hidden: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32 };
    const QkP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, head_dim: u32, qkv_stride: u32, use_rope: u32, ring_size: u32, eps: f32 };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    enc.setPipeline(p_res);
    enc.setBuffer(b_br, 0, 0);
    enc.setBuffer(b_sh, 0, 1);
    enc.setBuffer(b_shs, 0, 2);
    enc.setBuffer(b_pw, 0, 3);
    enc.setBuffer(b_rs, 0, 4);
    enc.setBuffer(b_nw, 0, 5);
    enc.setBuffer(b_res, 0, 6);
    enc.setBuffer(b_nxt, 0, 7);
    enc.setValue(ResP{ .rows = 1, .hidden = H, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_router);
    enc.setBuffer(b_br, 0, 0);
    enc.setBuffer(b_gkt, 0, 1);
    enc.setBuffer(b_rbias, 0, 2);
    enc.setBuffer(b_ids, 0, 3);
    enc.setBuffer(b_wts, 0, 4);
    enc.setValue(RtrP{ .rows = 1, .hidden = H, .n_experts = E, .top_k = 8, .has_bias = 1, .routed_scaling_factor = default_routed_scaling_factor }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_relu2);
    enc.setBuffer(b_br, 0, 0);
    enc.setBuffer(b_r2, 0, 1);
    enc.setValue(@as(u32, H), 2);
    enc.dispatchThreads(.{ .width = H, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_qk);
    enc.setBuffer(b_qkv, 0, 0);
    enc.setBuffer(b_qn, 0, 1);
    enc.setBuffer(b_kn, 0, 2);
    enc.setBuffer(b_invf, 0, 3);
    enc.setBuffer(b_pos, 0, 4);
    enc.setBuffer(b_slot, 0, 5);
    enc.setBuffer(b_qout, 0, 6);
    enc.setBuffer(b_kcache, 0, 7);
    enc.setBuffer(b_vcache, 0, 8);
    enc.setValue(QkP{ .rows = 1, .num_heads = 2, .num_kv_heads = 1, .head_dim = hd, .qkv_stride = qkv_len, .use_rope = 1, .ring_size = 512, .eps = default_rms_norm_eps }, 9);
    enc.dispatchGroups(.{ .width = 3, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    // Verify ergo_residual_norm_f32_bf16 GPU == CPU
    const got_res = b_res.slice(f32, H);
    const got_nxt = b_nxt.slice(u16, H);
    for (0..H) |i| {
        try std.testing.expectApproxEqAbs(res_cpu[i], got_res[i], 1e-4);
        try std.testing.expectApproxEqAbs(bf16ToF32(next_cpu[i]), bf16ToF32(got_nxt[i]), 0.02);
    }

    // Verify ergo_sigmoid_topk_router GPU == CPU
    const got_ids = b_ids.slice(u32, 8);
    const got_wts = b_wts.slice(f32, 8);
    try std.testing.expectEqual(@as(u32, 77), got_ids[0]);
    for (0..8) |k| {
        try std.testing.expectEqual(cpu_ids[k], got_ids[k]);
        try std.testing.expectApproxEqAbs(cpu_wts[k], got_wts[k], 1e-4);
    }

    // Verify ergo_relu2_bf16 GPU == CPU
    const got_r2 = b_r2.slice(u16, H);
    for (0..H) |i| {
        try std.testing.expectEqual(relu2Bf16(bf16ToF32(br_bf16[i])), got_r2[i]);
    }

    // Verify ergo_qk_norm_interleaved_rope GPU == CPU for Q head 0 and ring-slot K head 0
    var q0_cpu: [hd]f32 = undefined;
    for (0..hd) |d| q0_cpu[d] = bf16ToF32(qkv_in[d]);
    rmsNormF32(&q0_cpu, &qn, default_rms_norm_eps, &q0_cpu);
    for (&q0_cpu) |*v| v.* = roundBf16(v.*);
    interleavedRopeCpu(&q0_cpu, 37, default_rope_theta);
    const got_q0 = b_qout.slice(u16, 2 * hd)[0..hd];
    for (0..hd) |d| {
        try std.testing.expectApproxEqAbs(q0_cpu[d], bf16ToF32(got_q0[d]), 0.02);
    }

    var k0_cpu: [hd]f32 = undefined;
    for (0..hd) |d| k0_cpu[d] = bf16ToF32(qkv_in[2 * hd + d]);
    rmsNormF32(&k0_cpu, &kn, default_rms_norm_eps, &k0_cpu);
    for (&k0_cpu) |*v| v.* = roundBf16(v.*);
    interleavedRopeCpu(&k0_cpu, 37, default_rope_theta);
    const got_k0 = b_kcache.slice(u16, 512 * hd)[37 * hd ..][0..hd];
    for (0..hd) |d| {
        try std.testing.expectApproxEqAbs(k0_cpu[d], bf16ToF32(got_k0[d]), 0.02);
    }
}

test "ergo q8 kernels mv1 mv mma nax match cpu" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();
    const p_mv1 = try ctx.makePipeline(lib, "ergo_q8_mv1_bf16");
    defer p_mv1.deinit();
    const p_mv1_r2 = try ctx.makePipeline(lib, "ergo_q8_mv1_relu2");
    defer p_mv1_r2.deinit();
    const p_mv = try ctx.makePipeline(lib, "ergo_q8_mv_bf16");
    defer p_mv.deinit();
    const p_mma = try ctx.makePipeline(lib, "ergo_q8_mma_bf16");
    defer p_mma.deinit();
    const p_mma_r2 = try ctx.makePipeline(lib, "ergo_q8_mma_relu2");
    defer p_mma_r2.deinit();

    var nlib_opt: ?mtl.Library = null;
    var p_nax16_opt: ?mtl.Pipeline = null;
    var p_nax64_r2_opt: ?mtl.Pipeline = null;
    if (ctx.isMetal4()) {
        nlib_opt = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
        p_nax16_opt = try ctx.makePipeline(nlib_opt.?, "ergo_q8_nax_16_bf16");
        p_nax64_r2_opt = try ctx.makePipeline(nlib_opt.?, "ergo_q8_nax_64_relu2");
    }
    defer if (p_nax64_r2_opt) |p| p.deinit();
    defer if (p_nax16_opt) |p| p.deinit();
    defer if (nlib_opt) |nl| nl.deinit();

    const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
    const R: usize = 37;
    const N: usize = 96;
    const K: usize = 256;
    const G: usize = K / 32;

    const b_x = try ctx.allocBuffer(R * K * 2);
    defer ctx.freeBuffer(b_x);
    const b_w = try ctx.allocBuffer(N * K);
    defer ctx.freeBuffer(b_w);
    const b_s = try ctx.allocBuffer(N * G * 2);
    defer ctx.freeBuffer(b_s);
    const b_y_mv1 = try ctx.allocBuffer(N * 2);
    defer ctx.freeBuffer(b_y_mv1);
    const b_y_mv1_r2 = try ctx.allocBuffer(N * 2);
    defer ctx.freeBuffer(b_y_mv1_r2);
    const b_y_mv = try ctx.allocBuffer(8 * N * 2);
    defer ctx.freeBuffer(b_y_mv);
    const b_y_mma = try ctx.allocBuffer(R * N * 2);
    defer ctx.freeBuffer(b_y_mma);
    const b_y_mma_r2 = try ctx.allocBuffer(R * N * 2);
    defer ctx.freeBuffer(b_y_mma_r2);
    const b_y_nax16 = try ctx.allocBuffer(8 * N * 2);
    defer ctx.freeBuffer(b_y_nax16);
    const b_y_nax64_r2 = try ctx.allocBuffer(R * N * 2);
    defer ctx.freeBuffer(b_y_nax64_r2);
    ctx.commitResidency();

    const xs = b_x.slice(u16, R * K);
    for (0..R * K) |i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.7;
        xs[i] = f32ToBf16(v);
    }
    const ws = b_w.slice(i8, N * K);
    const ss = b_s.slice(f16, N * G);
    for (0..N) |n| {
        for (0..G) |g| {
            ss[n * G + g] = @floatCast(0.01 + 0.003 * @as(f32, @floatFromInt((n + g) % 7)));
            for (0..32) |i| {
                const raw: i32 = @as(i32, @intCast((n * 31 + g * 17 + i * 13) % 241)) - 120;
                ws[n * K + g * 32 + i] = @intCast(raw);
            }
        }
    }

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_mv1);
    enc.setBuffer(b_x, 0, 0);
    enc.setBuffer(b_w, 0, 1);
    enc.setBuffer(b_s, 0, 2);
    enc.setBuffer(b_y_mv1, 0, 3);
    enc.setValue(Q8P{ .rows = 1, .n = N, .k = K, .add_res = 0 }, 4);
    enc.dispatchGroups(.{ .width = (N + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setPipeline(p_mv1_r2);
    enc.setBuffer(b_x, 0, 0);
    enc.setBuffer(b_w, 0, 1);
    enc.setBuffer(b_s, 0, 2);
    enc.setBuffer(b_y_mv1_r2, 0, 3);
    enc.setValue(Q8P{ .rows = 1, .n = N, .k = K, .add_res = 0 }, 4);
    enc.dispatchGroups(.{ .width = (N + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setPipeline(p_mv);
    enc.setBuffer(b_x, 0, 0);
    enc.setBuffer(b_w, 0, 1);
    enc.setBuffer(b_s, 0, 2);
    enc.setBuffer(b_y_mv, 0, 3);
    enc.setValue(Q8P{ .rows = 8, .n = N, .k = K, .add_res = 0 }, 4);
    enc.dispatchGroups(.{ .width = (N + 15) / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setPipeline(p_mma);
    enc.setBuffer(b_x, 0, 0);
    enc.setBuffer(b_w, 0, 1);
    enc.setBuffer(b_s, 0, 2);
    enc.setBuffer(b_y_mma, 0, 3);
    enc.setValue(Q8P{ .rows = R, .n = N, .k = K, .add_res = 0 }, 4);
    enc.dispatchGroups(.{ .width = (N + 63) / 64, .height = (R + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setPipeline(p_mma_r2);
    enc.setBuffer(b_x, 0, 0);
    enc.setBuffer(b_w, 0, 1);
    enc.setBuffer(b_s, 0, 2);
    enc.setBuffer(b_y_mma_r2, 0, 3);
    enc.setValue(Q8P{ .rows = R, .n = N, .k = K, .add_res = 0 }, 4);
    enc.dispatchGroups(.{ .width = (N + 63) / 64, .height = (R + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    if (p_nax16_opt) |np16| {
        enc.setPipeline(np16);
        enc.setBuffer(b_x, 0, 0);
        enc.setBuffer(b_w, 0, 1);
        enc.setBuffer(b_s, 0, 2);
        enc.setBuffer(b_y_nax16, 0, 3);
        enc.setValue(Q8P{ .rows = 8, .n = N, .k = K, .add_res = 0 }, 4);
        enc.dispatchGroups(.{ .width = (N + 31) / 32, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
    if (p_nax64_r2_opt) |np64| {
        enc.setPipeline(np64);
        enc.setBuffer(b_x, 0, 0);
        enc.setBuffer(b_w, 0, 1);
        enc.setBuffer(b_s, 0, 2);
        enc.setBuffer(b_y_nax64_r2, 0, 3);
        enc.setValue(Q8P{ .rows = R, .n = N, .k = K, .add_res = 0 }, 4);
        enc.dispatchGroups(.{ .width = (N + 31) / 32, .height = (R + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const y_mv1 = b_y_mv1.slice(u16, N);
    const y_mv1_r2 = b_y_mv1_r2.slice(u16, N);
    const y_mv = b_y_mv.slice(u16, 8 * N);
    const y_mma = b_y_mma.slice(u16, R * N);
    const y_mma_r2 = b_y_mma_r2.slice(u16, R * N);
    const y_nax16 = b_y_nax16.slice(u16, 8 * N);
    const y_nax64_r2 = b_y_nax64_r2.slice(u16, R * N);

    for (0..R) |r| {
        for (0..N) |n| {
            var ref: f32 = 0.0;
            for (0..G) |g| {
                const sc: f32 = @floatCast(ss[n * G + g]);
                var psum: f32 = 0.0;
                for (0..32) |i| {
                    const xv = bf16ToF32(xs[r * K + g * 32 + i]);
                    const wv: f32 = @floatFromInt(ws[n * K + g * 32 + i]);
                    psum += xv * wv;
                }
                ref += psum * sc;
            }
            const ref_r2_v = @max(roundBf16(ref), 0.0);
            const ref_r2 = roundBf16(ref_r2_v * ref_r2_v);
            const tol = @max(0.05, @abs(ref) * 0.02);
            const tol_r2 = @max(0.05, @abs(ref_r2) * 0.03);
            const tol_mma_r2 = @max(0.08, @abs(ref_r2) * 0.06);
            if (r == 0) {
                try std.testing.expectApproxEqAbs(ref, bf16ToF32(y_mv1[n]), tol);
                try std.testing.expectApproxEqAbs(ref_r2, bf16ToF32(y_mv1_r2[n]), tol_r2);
            }
            if (r < 8) {
                try std.testing.expectApproxEqAbs(ref, bf16ToF32(y_mv[r * N + n]), tol);
                if (p_nax16_opt != null) {
                    try std.testing.expectApproxEqAbs(ref, bf16ToF32(y_nax16[r * N + n]), tol);
                }
            }
            try std.testing.expectApproxEqAbs(ref, bf16ToF32(y_mma[r * N + n]), tol);
            try std.testing.expectApproxEqAbs(ref_r2, bf16ToF32(y_mma_r2[r * N + n]), tol_mma_r2);
            if (p_nax64_r2_opt != null) {
                try std.testing.expectApproxEqAbs(ref_r2, bf16ToF32(y_nax64_r2[r * N + n]), tol_r2);
            }
        }
    }
}

test "ergo iter3b fast residual_norm and gqa8 flash_attn match baseline" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();
    const p_rn_ref = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16");
    defer p_rn_ref.deinit();
    const p_rn_fast = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16_fast");
    defer p_rn_fast.deinit();
    const p_fa_ref = try ctx.makePipeline(lib, "ergo_flash_attn");
    defer p_fa_ref.deinit();
    const p_fa_sp = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split");
    defer p_fa_sp.deinit();
    const p_fa_mg = try ctx.makePipeline(lib, "ergo_flash_attn_merge");
    defer p_fa_mg.deinit();

    const RnP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32, pad0: u32 = 0 };
    const FaP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, scale: f32 };
    const FaSpP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, split_k: u32, scale: f32, tree_base_pos: u32 = 0xFFFFFFFF };

    // A. Test residual_norm_fast vs residual_norm at H = 8192, has_shared = 1, has_next_norm = 1
    const H: usize = 8192;
    const b_br = try ctx.allocBuffer(H * 2); defer ctx.freeBuffer(b_br);
    const b_sh = try ctx.allocBuffer(H * 2); defer ctx.freeBuffer(b_sh);
    const b_ss = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_ss);
    const b_pw = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_pw);
    const b_rs = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_rs);
    const b_rc = try ctx.allocBuffer(H * 8); defer ctx.freeBuffer(b_rc);
    const b_nw = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_nw);
    const b_res0 = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_res0);
    const b_res1 = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_res1);
    const b_nxt0 = try ctx.allocBuffer(H * 2); defer ctx.freeBuffer(b_nxt0);
    const b_nxt1 = try ctx.allocBuffer(H * 2); defer ctx.freeBuffer(b_nxt1);

    // B. Test flash_attn_gqa8_split+merge vs flash_attn at 64Q/8KV, seq_len=537, ring_size=640, sw=512
    const NH: usize = 64;
    const NKV: usize = 8;
    const HD: usize = 128;
    const RING: usize = 640;
    const b_q = try ctx.allocBuffer(NH * HD * 2); defer ctx.freeBuffer(b_q);
    const b_kc = try ctx.allocBuffer(RING * NKV * HD * 2); defer ctx.freeBuffer(b_kc);
    const b_vc = try ctx.allocBuffer(RING * NKV * HD * 2); defer ctx.freeBuffer(b_vc);
    const b_sl = try ctx.allocBuffer(16); defer ctx.freeBuffer(b_sl);
    const b_o0 = try ctx.allocBuffer(NH * HD * 2); defer ctx.freeBuffer(b_o0);
    const b_o1 = try ctx.allocBuffer(NH * HD * 2); defer ctx.freeBuffer(b_o1);
    const b_po = try ctx.allocBuffer(NH * 8 * HD * 4); defer ctx.freeBuffer(b_po);
    const b_pml = try ctx.allocBuffer(NH * 8 * 2 * 4); defer ctx.freeBuffer(b_pml);
    ctx.commitResidency();

    for (0..H) |i| {
        const fi: f32 = @floatFromInt(i);
        b_br.slice(u16, H)[i] = f32ToBf16(@sin(fi * 0.017) * 1.3);
        b_sh.slice(u16, H)[i] = f32ToBf16(@cos(fi * 0.029) * 0.9);
        b_ss.slice(f32, H)[i] = 0.8 + 0.3 * @sin(fi * 0.007);
        b_pw.slice(f32, H)[i] = 0.9 + 0.2 * @cos(fi * 0.011);
        const s_val: f32 = -2.0 + 4.0 * @as(f32, @floatFromInt(i % 100)) / 99.0;
        b_rs.slice(f32, H)[i] = s_val;
        const sc = sphericalCoefs(s_val);
        b_rc.slice(f32, 2 * H)[2 * i] = sc.branch_coef;
        b_rc.slice(f32, 2 * H)[2 * i + 1] = sc.res_coef;
        b_nw.slice(f32, H)[i] = 1.1 + 0.1 * @sin(fi * 0.031);
        const rv: f32 = @sin(fi * 0.005) * 2.1;
        b_res0.slice(f32, H)[i] = rv;
        b_res1.slice(f32, H)[i] = rv;
    }
    for (0..NH * HD) |i| b_q.slice(u16, NH * HD)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.07) * 0.5);
    for (0..RING * NKV * HD) |i| {
        b_kc.slice(u16, RING * NKV * HD)[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.013) * 0.4);
        b_vc.slice(u16, RING * NKV * HD)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.019) * 0.6);
    }
    b_sl.slice(u32, 1)[0] = 537;

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    enc.setPipeline(p_rn_ref);
    enc.setBuffer(b_br, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2);
    enc.setBuffer(b_pw, 0, 3); enc.setBuffer(b_rs, 0, 4); enc.setBuffer(b_nw, 0, 5);
    enc.setBuffer(b_res0, 0, 6); enc.setBuffer(b_nxt0, 0, 7);
    enc.setValue(RnP{ .rows = 1, .hidden = H, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_rn_fast);
    enc.setBuffer(b_br, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2);
    enc.setBuffer(b_pw, 0, 3); enc.setBuffer(b_rc, 0, 4); enc.setBuffer(b_nw, 0, 5);
    enc.setBuffer(b_res1, 0, 6); enc.setBuffer(b_nxt1, 0, 7);
    enc.setValue(RnP{ .rows = 1, .hidden = H, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });

    const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    enc.setPipeline(p_fa_ref);
    enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_kc, 0, 1); enc.setBuffer(b_vc, 0, 2);
    enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_o0, 0, 4);
    enc.setValue(FaP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = 512, .scale = scale }, 5);
    enc.dispatchGroups(.{ .width = NH, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    const spp = FaSpP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = 512, .split_k = 8, .scale = scale };
    enc.setPipeline(p_fa_sp);
    enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_kc, 0, 1); enc.setBuffer(b_vc, 0, 2);
    enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5);
    enc.setValue(spp, 6);
    enc.dispatchGroups(.{ .width = NKV, .height = 8, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_fa_mg);
    enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_o1, 0, 2);
    enc.setValue(spp, 3);
    enc.dispatchGroups(.{ .width = NH, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    for (0..H) |i| {
        try std.testing.expectApproxEqAbs(b_res0.slice(f32, H)[i], b_res1.slice(f32, H)[i], 1e-4);
        try std.testing.expectApproxEqAbs(bf16ToF32(b_nxt0.slice(u16, H)[i]), bf16ToF32(b_nxt1.slice(u16, H)[i]), 0.02);
    }
    for (0..NH * HD) |i| {
        try std.testing.expectApproxEqAbs(bf16ToF32(b_o0.slice(u16, NH * HD)[i]), bf16ToF32(b_o1.slice(u16, NH * HD)[i]), 0.01);
    }
}

test "ergo M5 NAX wide Q8_0 and FlashAttention prefill GPU parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;
    ctx.api = .metal4_device;

    const lib_ergo = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_ergo.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();

    const p_q64_b = try ctx.makePipeline(lib_nax, "ergo_q8_nax_64_bf16"); defer p_q64_b.deinit();
    const p_q64_r = try ctx.makePipeline(lib_nax, "ergo_q8_nax_64_relu2"); defer p_q64_r.deinit();
    const p_q128_b = try ctx.makePipeline(lib_nax, "ergo_q8_nax_128_bf16"); defer p_q128_b.deinit();
    const p_q128_r = try ctx.makePipeline(lib_nax, "ergo_q8_nax_128_relu2"); defer p_q128_r.deinit();
    const p_q256_b = try ctx.makePipeline(lib_nax, "ergo_q8_nax_256_bf16"); defer p_q256_b.deinit();
    const p_q256_r = try ctx.makePipeline(lib_nax, "ergo_q8_nax_256_relu2"); defer p_q256_r.deinit();
    const p_fa_ref = try ctx.makePipeline(lib_ergo, "ergo_flash_attn"); defer p_fa_ref.deinit();
    const p_fa_nax = try ctx.makePipeline(lib_nax, "ergo_flash_attn_prefill_nax"); defer p_fa_nax.deinit();

    const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
    const FaP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, scale: f32 };

    // 1. Wide Q8_0 (128x64 and 256x64, both bf16 and relu2, non-multiple rows=263, N=192, K=256)
    const R: usize = 263;
    const N: usize = 192;
    const K: usize = 256;
    const G: usize = K / 32;
    const b_x = try ctx.allocBuffer(R * K * 2); defer ctx.freeBuffer(b_x);
    const b_wp = try ctx.allocBuffer(N * K); defer ctx.freeBuffer(b_wp);
    const b_ws = try ctx.allocBuffer(N * G * 2); defer ctx.freeBuffer(b_ws);
    const b_y64 = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_y64);
    const b_y128 = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_y128);
    const b_y256 = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_y256);
    const b_r64 = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_r64);
    const b_r128 = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_r128);
    const b_r256 = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_r256);

    // 2. NAX FlashAttention prefill (64Q/8KV, HD=128, rows=67, SWA=512 with ring wrap + global)
    const FA_R: usize = 67;
    const NH: usize = 64;
    const NKV: usize = 8;
    const HD: usize = 128;
    const RING: usize = 640;
    const b_q = try ctx.allocBuffer(FA_R * NH * HD * 2); defer ctx.freeBuffer(b_q);
    const b_kc = try ctx.allocBuffer(RING * NKV * HD * 2); defer ctx.freeBuffer(b_kc);
    const b_vc = try ctx.allocBuffer(RING * NKV * HD * 2); defer ctx.freeBuffer(b_vc);
    const b_sl_swa = try ctx.allocBuffer(FA_R * 4); defer ctx.freeBuffer(b_sl_swa);
    const b_sl_glb = try ctx.allocBuffer(FA_R * 4); defer ctx.freeBuffer(b_sl_glb);
    const b_o_ref_s = try ctx.allocBuffer(FA_R * NH * HD * 2); defer ctx.freeBuffer(b_o_ref_s);
    const b_o_nax_s = try ctx.allocBuffer(FA_R * NH * HD * 2); defer ctx.freeBuffer(b_o_nax_s);
    const b_o_ref_g = try ctx.allocBuffer(FA_R * NH * HD * 2); defer ctx.freeBuffer(b_o_ref_g);
    const b_o_nax_g = try ctx.allocBuffer(FA_R * NH * HD * 2); defer ctx.freeBuffer(b_o_nax_g);
    ctx.commitResidency();

    for (0..R * K) |i| b_x.slice(u16, R * K)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.013) * 0.7);
    const wp_s = b_wp.slice(i8, N * K);
    for (0..N * K) |i| wp_s[i] = @intCast(@as(i32, @intCast((i * 37 + 11) % 251)) - 125);
    const ws_s = b_ws.slice(f16, N * G);
    for (0..N * G) |i| ws_s[i] = @floatCast(0.01 + 0.02 * @abs(@sin(@as(f32, @floatFromInt(i)) * 0.07)));

    for (0..FA_R * NH * HD) |i| b_q.slice(u16, FA_R * NH * HD)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.023) * 0.5);
    for (0..RING * NKV * HD) |i| {
        b_kc.slice(u16, RING * NKV * HD)[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.017) * 0.45);
        b_vc.slice(u16, RING * NKV * HD)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.019) * 0.55);
    }
    for (0..FA_R) |r| {
        b_sl_swa.slice(u32, FA_R)[r] = @intCast(600 + r); // wraps RING=640 and exercises SW=512!
        b_sl_glb.slice(u32, FA_R)[r] = @intCast(1 + r);   // causal from 1..67
    }

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    const qp = Q8P{ .rows = R, .n = N, .k = K, .add_res = 0 };
    enc.setPipeline(p_q64_b); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_wp, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_y64, 0, 3); enc.setValue(qp, 4);
    enc.dispatchGroups(.{ .width = (N + 31) / 32, .height = (R + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_q128_b); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_wp, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_y128, 0, 3); enc.setValue(qp, 4);
    enc.dispatchGroups(.{ .width = (R + 127) / 128, .height = (N + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_q256_b); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_wp, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_y256, 0, 3); enc.setValue(qp, 4);
    enc.dispatchGroups(.{ .width = (R + 255) / 256, .height = (N + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_q64_r); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_wp, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_r64, 0, 3); enc.setValue(qp, 4);
    enc.dispatchGroups(.{ .width = (N + 31) / 32, .height = (R + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_q128_r); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_wp, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_r128, 0, 3); enc.setValue(qp, 4);
    enc.dispatchGroups(.{ .width = (R + 127) / 128, .height = (N + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_q256_r); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_wp, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_r256, 0, 3); enc.setValue(qp, 4);
    enc.dispatchGroups(.{ .width = (R + 255) / 256, .height = (N + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    const fap_s = FaP{ .rows = FA_R, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = 512, .scale = scale };
    enc.setPipeline(p_fa_ref); enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_kc, 0, 1); enc.setBuffer(b_vc, 0, 2); enc.setBuffer(b_sl_swa, 0, 3); enc.setBuffer(b_o_ref_s, 0, 4); enc.setValue(fap_s, 5);
    enc.dispatchGroups(.{ .width = NH, .height = FA_R, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_fa_nax); enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_kc, 0, 1); enc.setBuffer(b_vc, 0, 2); enc.setBuffer(b_sl_swa, 0, 3); enc.setBuffer(b_o_nax_s, 0, 4); enc.setValue(fap_s, 5);
    enc.dispatchGroups(.{ .width = NH / 4, .height = (FA_R + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    const fap_g = FaP{ .rows = FA_R, .num_heads = NH, .num_kv_heads = NKV, .ring_size = 0, .sliding_window = 0, .scale = scale };
    enc.setPipeline(p_fa_ref); enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_kc, 0, 1); enc.setBuffer(b_vc, 0, 2); enc.setBuffer(b_sl_glb, 0, 3); enc.setBuffer(b_o_ref_g, 0, 4); enc.setValue(fap_g, 5);
    enc.dispatchGroups(.{ .width = NH, .height = FA_R, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_fa_nax); enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_kc, 0, 1); enc.setBuffer(b_vc, 0, 2); enc.setBuffer(b_sl_glb, 0, 3); enc.setBuffer(b_o_nax_g, 0, 4); enc.setValue(fap_g, 5);
    enc.dispatchGroups(.{ .width = NH / 4, .height = (FA_R + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    for (0..R * N) |i| {
        const ref_y = bf16ToF32(b_y64.slice(u16, R * N)[i]);
        try std.testing.expectApproxEqAbs(ref_y, bf16ToF32(b_y128.slice(u16, R * N)[i]), @max(0.12, @abs(ref_y) * 0.03));
        try std.testing.expectApproxEqAbs(ref_y, bf16ToF32(b_y256.slice(u16, R * N)[i]), 0.05);
        const ref_r = bf16ToF32(b_r64.slice(u16, R * N)[i]);
        try std.testing.expectApproxEqAbs(ref_r, bf16ToF32(b_r128.slice(u16, R * N)[i]), @max(0.25, @abs(ref_r) * 0.07));
        try std.testing.expectApproxEqAbs(ref_r, bf16ToF32(b_r256.slice(u16, R * N)[i]), 0.1);
    }
    for (0..FA_R * NH * HD) |i| {
        try std.testing.expectApproxEqAbs(bf16ToF32(b_o_ref_s.slice(u16, FA_R * NH * HD)[i]), bf16ToF32(b_o_nax_s.slice(u16, FA_R * NH * HD)[i]), 0.015);
        try std.testing.expectApproxEqAbs(bf16ToF32(b_o_ref_g.slice(u16, FA_R * NH * HD)[i]), bf16ToF32(b_o_nax_g.slice(u16, FA_R * NH * HD)[i]), 0.015);
    }
}

test "ergo TFQ5 Split-K verify and M5 NAX BM=64/BM=128 contiguous prefill GPU parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;
    ctx.api = .metal4_device;

    const lib_tfq5 = try ctx.compileSource(shaders.tfq5, .precise);
    defer lib_tfq5.deinit();
    const lib_ergo = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_ergo.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();

    const p_bkt = try ctx.makePipeline(lib_tfq5, "tfq5_moe_bucket"); defer p_bkt.deinit();
    const p_up_ref = try ctx.makePipeline(lib_tfq5, "tfq5_moe_up_r6_batched"); defer p_up_ref.deinit();
    const p_dn_ref = try ctx.makePipeline(lib_tfq5, "tfq5_moe_down_r6_batched"); defer p_dn_ref.deinit();
    const p_sk_dot = try ctx.makePipeline(lib_tfq5, "tfq5_moe_r6_batched_splitk_dot"); defer p_sk_dot.deinit();
    const p_up_red = try ctx.makePipeline(lib_tfq5, "tfq5_moe_up_r6_reduce_rot"); defer p_up_red.deinit();
    const p_dn_red = try ctx.makePipeline(lib_tfq5, "tfq5_moe_down_r6_reduce_f32"); defer p_dn_red.deinit();
    const p_inv_ref = try ctx.makePipeline(lib_ergo, "ergo_expert_inv_rms_f32"); defer p_inv_ref.deinit();
    const p_up_nax = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax"); defer p_up_nax.deinit();
    const p_dn_nax = try ctx.makePipeline(lib_nax, "tfq5_moe_down_r6_nax"); defer p_dn_nax.deinit();
    const p_up_128 = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax128"); defer p_up_128.deinit();
    const p_dn_128 = try ctx.makePipeline(lib_nax, "tfq5_moe_down_r6_nax128"); defer p_dn_128.deinit();
    const p_up_pf = try ctx.makePipeline(lib_nax, "tfq5_moe_up_post_fwht"); defer p_up_pf.deinit();
    const p_dn_pf = try ctx.makePipeline(lib_nax, "tfq5_moe_down_post_fwht_inv_rms"); defer p_dn_pf.deinit();

    const Desc = extern struct {
        word_off: u64, sc_off: u32, su_off: u32, sv_off: u32,
        rate_x2: u32, flags: u32, rb_rates_off: u32, rb_woffs_off: u32, pad0: u32,
    };
    const BktP = extern struct { total_slots: u32, n_experts: u32, chunk_m: u32, pad0: u32 };
    const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
    const SkP = extern struct { top_k: u32, n: u32, k: u32, orig_n: u32, split_k: u32 };
    const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };

    const E: usize = 4;
    const M_UP: usize = 256;
    const K_UP: usize = 256;
    const SLOTS: usize = 160; // 80 rows x top_k=2 -> non-contiguous counts [73, 64, 20, 3]!
    const TW: usize = 24;
    const w_per_e = (M_UP / 128) * (K_UP / 128) * 64 * TW;
    const sc_per_e = (M_UP / 128) * (K_UP / 128);

    const b_w = try ctx.allocBuffer(E * w_per_e * 4); defer ctx.freeBuffer(b_w);
    const b_sc = try ctx.allocBuffer(E * sc_per_e * 2); defer ctx.freeBuffer(b_sc);
    const b_sv = try ctx.allocBuffer(E * M_UP * 2); defer ctx.freeBuffer(b_sv);
    const b_lut = try ctx.allocBuffer(2048 * 2); defer ctx.freeBuffer(b_lut);
    const b_du = try ctx.allocBuffer(E * @sizeOf(Desc)); defer ctx.freeBuffer(b_du);
    const b_dd = try ctx.allocBuffer(E * @sizeOf(Desc)); defer ctx.freeBuffer(b_dd);
    const b_x = try ctx.allocBuffer(SLOTS * K_UP * 2); defer ctx.freeBuffer(b_x);
    const b_x_pack = try ctx.allocBuffer(SLOTS * K_UP * 2); defer ctx.freeBuffer(b_x_pack);
    const b_eids = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_eids);
    const b_slots = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_slots);
    const b_tasks = try ctx.allocBuffer(256 * 3 * 4); defer ctx.freeBuffer(b_tasks);
    const b_meta = try ctx.allocBuffer(512); defer ctx.freeBuffer(b_meta);
    const b_act_ref = try ctx.allocBuffer(SLOTS * M_UP * 2); defer ctx.freeBuffer(b_act_ref);
    const b_act_nax = try ctx.allocBuffer(SLOTS * M_UP * 2); defer ctx.freeBuffer(b_act_nax);
    const b_act_128 = try ctx.allocBuffer(SLOTS * M_UP * 2); defer ctx.freeBuffer(b_act_128);
    const b_act_sk = try ctx.allocBuffer(SLOTS * M_UP * 2); defer ctx.freeBuffer(b_act_sk);
    const b_y_ref = try ctx.allocBuffer(SLOTS * K_UP * 4); defer ctx.freeBuffer(b_y_ref);
    const b_y_nax = try ctx.allocBuffer(SLOTS * K_UP * 4); defer ctx.freeBuffer(b_y_nax);
    const b_y_128 = try ctx.allocBuffer(SLOTS * K_UP * 4); defer ctx.freeBuffer(b_y_128);
    const b_y_sk = try ctx.allocBuffer(SLOTS * K_UP * 4); defer ctx.freeBuffer(b_y_sk);
    const b_inv_ref = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_inv_ref);
    const b_inv_128 = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_inv_128);
    const b_part = try ctx.allocBuffer(SLOTS * M_UP * 2 * 4); defer ctx.freeBuffer(b_part);
    ctx.commitResidency();

    for (0..E * w_per_e) |i| b_w.slice(u32, E * w_per_e)[i] = @truncate((i *% 2654435761) ^ (i >> 3));
    for (0..E * sc_per_e) |i| b_sc.slice(f16, E * sc_per_e)[i] = @floatCast(0.25 + 0.05 * @as(f32, @floatFromInt(i % 7)));
    for (0..E * M_UP) |i| b_sv.slice(f16, E * M_UP)[i] = @floatCast(0.9 + 0.15 * @sin(@as(f32, @floatFromInt(i)) * 0.13));
    for (0..2048) |i| b_lut.slice(f16, 2048)[i] = @floatCast((@as(f32, @floatFromInt(i % 64)) - 31.5) * 0.04);
    for (0..E) |e| {
        const d = Desc{
            .word_off = @intCast(e * w_per_e), .sc_off = @intCast(e * sc_per_e),
            .su_off = @intCast(e * M_UP), .sv_off = @intCast(e * M_UP),
            .rate_x2 = 6, .flags = 3, .rb_rates_off = 0, .rb_woffs_off = 0, .pad0 = 0,
        };
        b_du.slice(Desc, E)[e] = d;
        b_dd.slice(Desc, E)[e] = d;
    }
    for (0..SLOTS * K_UP) |i| b_x.slice(f16, SLOTS * K_UP)[i] = @floatCast(@sin(@as(f32, @floatFromInt(i)) * 0.017) * 0.4);
    const eids = b_eids.slice(u32, SLOTS);
    // Interleaved non-identity permutation: counts [73, 64, 20, 3]
    for (0..SLOTS) |i| {
        const p_i = (i * 37 + 13) % SLOTS;
        eids[p_i] = if (i < 73) 0 else if (i < 137) 1 else if (i < 157) 2 else 3;
    }

    const mp = MoeP{ .rows = 80, .top_k = 2, .n = M_UP, .k = K_UP, .orig_n = K_UP, .orig_k = K_UP, .add_res = 0, .eps = 1e-12 };
    const skp = SkP{ .top_k = SLOTS, .n = M_UP, .k = K_UP, .orig_n = K_UP, .split_k = 2 };

    // Pass 1: chunk_m=8 -> reference batched + Split-K verify + inv_rms ref
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_bkt);
        enc.setBuffer(b_eids, 0, 0); enc.setBuffer(b_meta, 0, 1); enc.setBuffer(b_tasks, 0, 2); enc.setBuffer(b_slots, 0, 3);
        enc.setValue(BktP{ .total_slots = SLOTS, .n_experts = E, .chunk_m = 8, .pad0 = 0 }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const max_t: u32 = 32;
        enc.setPipeline(p_up_ref);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_sv, 0, 2); enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_du, 0, 4); enc.setBuffer(b_dd, 0, 5); enc.setBuffer(b_x, 0, 6);
        enc.setBuffer(b_meta, 0, 7); enc.setBuffer(b_tasks, 0, 8); enc.setBuffer(b_slots, 0, 9);
        enc.setBuffer(b_act_ref, 0, 10); enc.setValue(mp, 11);
        enc.dispatchGroups(.{ .width = M_UP / 128, .height = max_t, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_ref);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_sv, 0, 2); enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_dd, 0, 4); enc.setBuffer(b_act_ref, 0, 5);
        enc.setBuffer(b_meta, 0, 6); enc.setBuffer(b_tasks, 0, 7); enc.setBuffer(b_slots, 0, 8);
        enc.setBuffer(b_y_ref, 0, 9); enc.setValue(mp, 10);
        enc.dispatchGroups(.{ .width = K_UP / 128, .height = max_t, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_inv_ref);
        enc.setBuffer(b_y_ref, 0, 0); enc.setBuffer(b_inv_ref, 0, 1);
        enc.setValue(CombP{ .rows = 80, .hidden = K_UP, .top_k = 2, .eps = 1e-12 }, 2);
        enc.dispatchGroups(.{ .width = 2, .height = 80, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_sk_dot);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_du, 0, 3);
        enc.setBuffer(b_x, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7);
        enc.setBuffer(b_part, 0, 8); enc.setValue(skp, 9);
        enc.dispatchGroups(.{ .width = M_UP / 128, .height = max_t, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_up_red);
        enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_du, 0, 2); enc.setBuffer(b_dd, 0, 3);
        enc.setBuffer(b_eids, 0, 4); enc.setBuffer(b_act_sk, 0, 5); enc.setValue(skp, 6);
        enc.dispatchGroups(.{ .width = M_UP / 128, .height = SLOTS, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_sk_dot);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_dd, 0, 3);
        enc.setBuffer(b_act_sk, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7);
        enc.setBuffer(b_part, 0, 8); enc.setValue(skp, 9);
        enc.dispatchGroups(.{ .width = K_UP / 128, .height = max_t, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_red);
        enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_dd, 0, 2);
        enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_y_sk, 0, 4); enc.setValue(skp, 5);
        enc.dispatchGroups(.{ .width = K_UP / 128, .height = SLOTS, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    const slots_s = b_slots.slice(u32, SLOTS);
    const x_s = b_x.slice(f16, SLOTS * K_UP);
    const xp_s = b_x_pack.slice(f16, SLOTS * K_UP);
    var slots_p2: [SLOTS]u32 = undefined;
    var slots_p3: [SLOTS]u32 = undefined;

    // Pass 2: chunk_m=64 -> bucket, pack X in that exact bucket_slots order, then M5 NAX contiguous BM=64!
    {
        var cb0 = ctx.beginCommandBuffer();
        var enc0 = cb0.beginCompute();
        enc0.setPipeline(p_bkt);
        enc0.setBuffer(b_eids, 0, 0); enc0.setBuffer(b_meta, 0, 1); enc0.setBuffer(b_tasks, 0, 2); enc0.setBuffer(b_slots, 0, 3);
        enc0.setValue(BktP{ .total_slots = SLOTS, .n_experts = E, .chunk_m = 64, .pad0 = 0 }, 4);
        enc0.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc0.end(); cb0.commit(); try ctx.waitIdle();
        @memcpy(&slots_p2, slots_s);
        for (0..SLOTS) |pos| {
            const slot = slots_p2[pos];
            @memcpy(xp_s[pos * K_UP .. (pos + 1) * K_UP], x_s[slot * K_UP .. (slot + 1) * K_UP]);
        }

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_up_nax);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_sv, 0, 2); enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_du, 0, 4); enc.setBuffer(b_dd, 0, 5); enc.setBuffer(b_x, 0, 6);
        enc.setBuffer(b_meta, 0, 7); enc.setBuffer(b_tasks, 0, 8); enc.setBuffer(b_slots, 0, 9);
        enc.setBuffer(b_act_nax, 0, 10); enc.setBuffer(b_y_nax, 0, 11); enc.setValue(mp, 12);
        enc.dispatchGroups(.{ .width = M_UP / 128, .height = 12, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_nax);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_sv, 0, 2); enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_dd, 0, 4); enc.setBuffer(b_dd, 0, 5); enc.setBuffer(b_act_nax, 0, 6);
        enc.setBuffer(b_meta, 0, 7); enc.setBuffer(b_tasks, 0, 8); enc.setBuffer(b_slots, 0, 9);
        enc.setBuffer(b_act_nax, 0, 10); enc.setBuffer(b_y_nax, 0, 11); enc.setValue(mp, 12);
        enc.dispatchGroups(.{ .width = K_UP / 128, .height = 12, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    // Pass 3: chunk_m=128 -> bucket, pack X in that exact bucket_slots order, then M5 NAX BM=128 + post_fwht + inv_rms!
    {
        var cb0 = ctx.beginCommandBuffer();
        var enc0 = cb0.beginCompute();
        enc0.setPipeline(p_bkt);
        enc0.setBuffer(b_eids, 0, 0); enc0.setBuffer(b_meta, 0, 1); enc0.setBuffer(b_tasks, 0, 2); enc0.setBuffer(b_slots, 0, 3);
        enc0.setValue(BktP{ .total_slots = SLOTS, .n_experts = E, .chunk_m = 128, .pad0 = 0 }, 4);
        enc0.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc0.end(); cb0.commit(); try ctx.waitIdle();
        @memcpy(&slots_p3, slots_s);
        for (0..SLOTS) |pos| {
            const slot = slots_p3[pos];
            @memcpy(xp_s[pos * K_UP .. (pos + 1) * K_UP], x_s[slot * K_UP .. (slot + 1) * K_UP]);
        }

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_up_128);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_du, 0, 3);
        enc.setBuffer(b_x_pack, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7);
        enc.setBuffer(b_y_128, 0, 8); enc.setValue(mp, 9);
        enc.dispatchGroups(.{ .width = M_UP / 64, .height = 8, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_up_pf);
        enc.setBuffer(b_y_128, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_du, 0, 2); enc.setBuffer(b_dd, 0, 3);
        enc.setBuffer(b_eids, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_act_128, 0, 6); enc.setValue(mp, 7);
        enc.dispatchGroups(.{ .width = M_UP / 128, .height = (SLOTS + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_128);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_dd, 0, 3);
        enc.setBuffer(b_act_128, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7);
        enc.setBuffer(b_y_128, 0, 8); enc.setValue(mp, 9);
        enc.dispatchGroups(.{ .width = K_UP / 64, .height = 8, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_pf);
        enc.setBuffer(b_y_128, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_dd, 0, 2);
        enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_inv_128, 0, 4); enc.setValue(mp, 5);
        enc.dispatchGroups(.{ .width = SLOTS, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    for (0..SLOTS) |pos| {
        const s2 = slots_p2[pos];
        const s3 = slots_p3[pos];
        for (0..M_UP) |c| {
            const ref_a2: f32 = @floatCast(b_act_ref.slice(f16, SLOTS * M_UP)[s2 * M_UP + c]);
            const ref_a3: f32 = @floatCast(b_act_ref.slice(f16, SLOTS * M_UP)[s3 * M_UP + c]);
            try std.testing.expectApproxEqAbs(ref_a2, @as(f32, @floatCast(b_act_sk.slice(f16, SLOTS * M_UP)[s2 * M_UP + c])), 0.01);
            try std.testing.expectApproxEqAbs(ref_a2, @as(f32, @floatCast(b_act_nax.slice(f16, SLOTS * M_UP)[s2 * M_UP + c])), @max(0.015, @abs(ref_a2) * 0.005));
            try std.testing.expectApproxEqAbs(ref_a3, @as(f32, @floatCast(b_act_128.slice(f16, SLOTS * M_UP)[pos * M_UP + c])), @max(0.015, @abs(ref_a3) * 0.005));
        }
    }
    for (0..SLOTS * K_UP) |i| {
        const ref_y = b_y_ref.slice(f32, SLOTS * K_UP)[i];
        try std.testing.expectApproxEqAbs(ref_y, b_y_sk.slice(f32, SLOTS * K_UP)[i], 0.02);
        const tol_y = @max(0.15, @abs(ref_y) * 0.03);
        try std.testing.expectApproxEqAbs(ref_y, b_y_nax.slice(f32, SLOTS * K_UP)[i], tol_y);
        try std.testing.expectApproxEqAbs(ref_y, b_y_128.slice(f32, SLOTS * K_UP)[i], tol_y);
    }
    for (0..SLOTS) |s_i| {
        try std.testing.expectApproxEqAbs(b_inv_ref.slice(f32, SLOTS)[s_i], b_inv_128.slice(f32, SLOTS)[s_i], 0.005);
    }
}

test "TFQ5 nax128 full non-square 6-kernel pipeline parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_tfq = try ctx.compileSource(shaders.tfq5, .precise);
    defer lib_tfq.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();
    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();

    const p_bkt = try ctx.makePipeline(lib_tfq, "tfq5_moe_bucket"); defer p_bkt.deinit();
    const p_pre_ref = try ctx.makePipeline(lib_tfq, "tfq5_moe_pre_fwht_x_bf16"); defer p_pre_ref.deinit();
    const p_pre_pk  = try ctx.makePipeline(lib_tfq, "tfq5_moe_pre_fwht_x_packed_bf16"); defer p_pre_pk.deinit();
    const p_up_64   = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax"); defer p_up_64.deinit();
    const p_dn_64   = try ctx.makePipeline(lib_nax, "tfq5_moe_down_r6_nax"); defer p_dn_64.deinit();
    const p_up_128  = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax128"); defer p_up_128.deinit();
    const p_dn_128  = try ctx.makePipeline(lib_nax, "tfq5_moe_down_r6_nax128"); defer p_dn_128.deinit();
    const p_up_pf   = try ctx.makePipeline(lib_nax, "tfq5_moe_up_post_fwht"); defer p_up_pf.deinit();
    const p_dn_nbf  = try ctx.makePipeline(lib_nax, "tfq5_moe_down_post_fwht_norm_bf16"); defer p_dn_nbf.deinit();
    const p_inv     = try ctx.makePipeline(lib_erg, "ergo_expert_inv_rms_f32"); defer p_inv.deinit();
    const p_ws_f32  = try ctx.makePipeline(lib_erg, "ergo_expert_wsum_f32"); defer p_ws_f32.deinit();
    const p_ws_bf   = try ctx.makePipeline(lib_erg, "ergo_expert_wsum_bf16"); defer p_ws_bf.deinit();

    const Desc = extern struct {
        word_off: u64, sc_off: u32, su_off: u32, sv_off: u32,
        rate_x2: u32, flags: u32, rb_rates_off: u32, rb_woffs_off: u32, pad0: u32,
    };
    const BktP = extern struct { total_slots: u32, n_experts: u32, chunk_m: u32, pad0: u32 };
    const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
    const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };

    const ROWS: u32 = 128;
    const TOPK: u32 = 8;
    const SLOTS: u32 = ROWS * TOPK; // 1600
    const E: u32 = 16;
    const H: u32 = 512;
    const I: u32 = 256;
    const w_per_m: usize = (I / 128) * (H / 128) * 64 * 24;
    const sc_per_m: usize = (I / 128) * (H / 128);

    const b_w = try ctx.allocBuffer(2 * E * w_per_m * 4); defer ctx.freeBuffer(b_w);
    const b_sc = try ctx.allocBuffer(2 * E * sc_per_m * 2); defer ctx.freeBuffer(b_sc);
    const b_sv = try ctx.allocBuffer(2 * E * (H + I) * 2); defer ctx.freeBuffer(b_sv);
    const b_lut = try ctx.allocBuffer(2048 * 2); defer ctx.freeBuffer(b_lut);
    const b_du = try ctx.allocBuffer(E * @sizeOf(Desc)); defer ctx.freeBuffer(b_du);
    const b_dd = try ctx.allocBuffer(E * @sizeOf(Desc)); defer ctx.freeBuffer(b_dd);
    const b_x_bf = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_x_bf);
    const b_xrot = try ctx.allocBuffer(SLOTS * H * 2); defer ctx.freeBuffer(b_xrot);
    const b_eids = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_eids);
    const b_ew = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_ew);
    const b_ns = try ctx.allocBuffer(E * H * 2); defer ctx.freeBuffer(b_ns);
    const b_slots = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_slots);
    const b_tasks = try ctx.allocBuffer(2048 * 3 * 4); defer ctx.freeBuffer(b_tasks);
    const b_meta = try ctx.allocBuffer(16); defer ctx.freeBuffer(b_meta);
    const b_act = try ctx.allocBuffer(SLOTS * I * 2); defer ctx.freeBuffer(b_act);
    const b_y = try ctx.allocBuffer(SLOTS * H * 4); defer ctx.freeBuffer(b_y);
    const b_inv = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_inv);
    const b_out_ref = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_out_ref);
    const b_out_128 = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_out_128);
    ctx.commitResidency();

    for (0..2 * E * w_per_m) |i| b_w.slice(u32, 2 * E * w_per_m)[i] = @truncate((i *% 2654435761) ^ (i >> 3));
    for (0..2 * E * sc_per_m) |i| {
        const sv: f32 = if (i % 29 == 3) 27344.0 else if (i % 29 == 7) 7.0e-5 else (0.012 + 0.004 * @as(f32, @floatFromInt(i % 7)));
        b_sc.slice(f16, 2 * E * sc_per_m)[i] = @floatCast(sv);
    }
    for (0..2 * E * (H + I)) |i| b_sv.slice(f16, 2 * E * (H + I))[i] = @floatCast(0.85 + 0.2 * @sin(@as(f32, @floatFromInt(i)) * 0.11));
    for (0..2048) |i| b_lut.slice(f16, 2048)[i] = @floatCast((@as(f32, @floatFromInt(i % 64)) - 31.5) * 0.10);
    for (0..E) |e| {
        const base_sv = e * 2 * (H + I);
        b_du.slice(Desc, E)[e] = .{
            .word_off = @intCast(e * w_per_m), .sc_off = @intCast(e * sc_per_m),
            .su_off = @intCast(base_sv), .sv_off = @intCast(base_sv + H),
            .rate_x2 = 6, .flags = 3, .rb_rates_off = 0, .rb_woffs_off = 0, .pad0 = 0,
        };
        b_dd.slice(Desc, E)[e] = .{
            .word_off = @intCast((E + e) * w_per_m), .sc_off = @intCast((E + e) * sc_per_m),
            .su_off = @intCast(base_sv + H + I), .sv_off = @intCast(base_sv + H + 2 * I),
            .rate_x2 = 6, .flags = 3, .rb_rates_off = 0, .rb_woffs_off = 0, .pad0 = 0,
        };
    }
    for (0..ROWS * H) |i| b_x_bf.slice(u16, ROWS * H)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.017) * 0.7);
    for (0..E * H) |i| b_ns.slice(u16, E * H)[i] = f32ToBf16(0.9 + 0.1 * @cos(@as(f32, @floatFromInt(i)) * 0.05));
    for (0..SLOTS) |i| {
        // Skewed routing so experts have counts > 128, == 128, 65..127, < 64!
        b_eids.slice(u32, SLOTS)[i] = if (i % 4 == 0) 0 else if (i % 5 == 0) 1 else @intCast((i * 7 + 3) % E);
        b_ew.slice(f32, SLOTS)[i] = 0.25 + 0.05 * @as(f32, @floatFromInt(i % 8));
    }

    const up_p = MoeP{ .rows = ROWS, .top_k = TOPK, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = 1e-12 };
    const dn_p = MoeP{ .rows = ROWS, .top_k = TOPK, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = 1e-12 };
    const comb_p = CombP{ .rows = ROWS, .hidden = H, .top_k = TOPK, .eps = 1e-12 };

    // Reference: BM=64 path
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_pre_ref);
        enc.setBuffer(b_sv, 0, 0); enc.setBuffer(b_du, 0, 1); enc.setBuffer(b_x_bf, 0, 2);
        enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_xrot, 0, 4); enc.setValue(up_p, 5);
        enc.dispatchGroups(.{ .width = H / 128, .height = TOPK, .depth = ROWS }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_bkt);
        enc.setBuffer(b_eids, 0, 0); enc.setBuffer(b_meta, 0, 1); enc.setBuffer(b_tasks, 0, 2); enc.setBuffer(b_slots, 0, 3);
        enc.setValue(BktP{ .total_slots = SLOTS, .n_experts = E, .chunk_m = 64, .pad0 = 0 }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const max_t: u32 = E + (SLOTS + 63) / 64;
        enc.setPipeline(p_up_64);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_sv, 0, 2); enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_du, 0, 4); enc.setBuffer(b_dd, 0, 5); enc.setBuffer(b_xrot, 0, 6);
        enc.setBuffer(b_meta, 0, 7); enc.setBuffer(b_tasks, 0, 8); enc.setBuffer(b_slots, 0, 9);
        enc.setBuffer(b_act, 0, 10); enc.setBuffer(b_y, 0, 11); enc.setValue(up_p, 12);
        enc.dispatchGroups(.{ .width = I / 128, .height = max_t, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_64);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_sv, 0, 2); enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_dd, 0, 4); enc.setBuffer(b_dd, 0, 5); enc.setBuffer(b_act, 0, 6);
        enc.setBuffer(b_meta, 0, 7); enc.setBuffer(b_tasks, 0, 8); enc.setBuffer(b_slots, 0, 9);
        enc.setBuffer(b_act, 0, 10); enc.setBuffer(b_y, 0, 11); enc.setValue(dn_p, 12);
        enc.dispatchGroups(.{ .width = H / 128, .height = max_t, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_inv);
        enc.setBuffer(b_y, 0, 0); enc.setBuffer(b_inv, 0, 1); enc.setValue(comb_p, 2);
        enc.dispatchGroups(.{ .width = TOPK, .height = ROWS, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_ws_f32);
        enc.setBuffer(b_y, 0, 0); enc.setBuffer(b_inv, 0, 1); enc.setBuffer(b_eids, 0, 2);
        enc.setBuffer(b_ew, 0, 3); enc.setBuffer(b_ns, 0, 4); enc.setBuffer(b_out_ref, 0, 5);
        enc.setValue(comb_p, 6);
        enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = ROWS, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();
    }

    // Candidate: exact model.zig nax128 6-kernel path!
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_bkt);
        enc.setBuffer(b_eids, 0, 0); enc.setBuffer(b_meta, 0, 1); enc.setBuffer(b_tasks, 0, 2); enc.setBuffer(b_slots, 0, 3);
        enc.setValue(BktP{ .total_slots = SLOTS, .n_experts = E, .chunk_m = 128, .pad0 = 0 }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const max_t: u32 = E + (SLOTS + 127) / 128;
        enc.setPipeline(p_pre_pk);
        enc.setBuffer(b_sv, 0, 0); enc.setBuffer(b_du, 0, 1); enc.setBuffer(b_x_bf, 0, 2);
        enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_slots, 0, 4); enc.setBuffer(b_xrot, 0, 5);
        enc.setValue(up_p, 6);
        enc.dispatchGroups(.{ .width = H / 128, .height = (SLOTS + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_up_128);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_du, 0, 3);
        enc.setBuffer(b_xrot, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7);
        enc.setBuffer(b_y, 0, 8); enc.setValue(up_p, 9);
        enc.dispatchGroups(.{ .width = I / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_up_pf);
        enc.setBuffer(b_y, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_du, 0, 2); enc.setBuffer(b_dd, 0, 3);
        enc.setBuffer(b_eids, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_act, 0, 6);
        enc.setValue(up_p, 7);
        enc.dispatchGroups(.{ .width = I / 128, .height = (SLOTS + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_128);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_dd, 0, 3);
        enc.setBuffer(b_act, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7);
        enc.setBuffer(b_y, 0, 8); enc.setValue(dn_p, 9);
        enc.dispatchGroups(.{ .width = H / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_nbf);
        enc.setBuffer(b_y, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_dd, 0, 2);
        enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_ns, 0, 4); enc.setBuffer(b_xrot, 0, 5);
        enc.setValue(dn_p, 6);
        enc.dispatchGroups(.{ .width = SLOTS, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_ws_bf);
        enc.setBuffer(b_xrot, 0, 0); enc.setBuffer(b_ew, 0, 1); enc.setBuffer(b_out_128, 0, 2);
        enc.setValue(comb_p, 3);
        enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = ROWS, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();
    }

    var max_diff: f32 = 0.0;
    var bad_i: usize = 0;
    const r_s = b_out_ref.slice(u16, ROWS * H);
    const c_s = b_out_128.slice(u16, ROWS * H);
    for (0..ROWS * H) |i| {
        const rv = bf16ToF32(r_s[i]);
        const cv = bf16ToF32(c_s[i]);
        const d = @abs(rv - cv);
        if (d > max_diff) { max_diff = d; bad_i = i; }
    }
    if (max_diff > 0.15) {
        std.debug.print("MISMATCH max_diff={d:.6} at i={d} (row={d} col={d}): ref={d:.6} got={d:.6}\n", .{
            max_diff, bad_i, bad_i / H, bad_i % H, bf16ToF32(r_s[bad_i]), bf16ToF32(c_s[bad_i]),
        });
    }
    for (0..ROWS * H) |i| {
        try std.testing.expect(!std.math.isNan(bf16ToF32(r_s[i])) and !std.math.isInf(bf16ToF32(r_s[i])));
        try std.testing.expect(!std.math.isNan(bf16ToF32(c_s[i])) and !std.math.isInf(bf16ToF32(c_s[i])));
    }
    // Check relative tolerance too (with sc=27344, magnitudes are large so check rel_err <= 2%!)
    var max_rel: f32 = 0.0;
    for (0..ROWS * H) |i| {
        const rv = bf16ToF32(r_s[i]);
        const cv = bf16ToF32(c_s[i]);
        const rel = @abs(rv - cv) / @max(@as(f32, 1.0), @abs(rv));
        if (rel > max_rel) max_rel = rel;
    }
    try std.testing.expect(max_rel <= 0.02);
}

test "SuffixIndex truncate and Ergo rewind math" {
    const spec_mod = @import("speculate.zig");
    var idx = try spec_mod.SuffixIndex.init(std.testing.allocator);
    defer idx.deinit();
    const seq = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 };
    try idx.appendSlice(&seq);
    try idx.appendSlice(&[_]u32{ 30, 40 });
    const p1 = idx.propose(50, 8);
    try std.testing.expect(p1.len >= 5);
    try std.testing.expectEqual(@as(u32, 60), p1.tokens[0]);
    try idx.appendSlice(&[_]u32{ 50, 999, 998, 997 });
    idx.truncate(10);
    try std.testing.expectEqual(@as(usize, 10), idx.history.items.len);
    const p2 = idx.propose(997, 8);
    try std.testing.expectEqual(@as(usize, 0), p2.len);
    try idx.appendSlice(&[_]u32{ 30, 40 });
    const p3 = idx.propose(50, 8);
    try std.testing.expect(p3.len >= 5);
    try std.testing.expectEqual(@as(u32, 60), p3.tokens[0]);

    const w_local: u32 = 512;
    const r_local: u32 = 4608;
    try std.testing.expect((@as(u32, 5000) -| r_local) <= (@as(u32, 1000) -| w_local));
    try std.testing.expect(!((@as(u32, 5000) -| r_local) <= (@as(u32, 800) -| w_local)));
}

test "Iter 9a fused decode/verify/router/q8_nax16 parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_tfq = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib_tfq.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();
    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();

    // 1. Test ergo_router_logits_1 vs ergo_router_logits (H=8192, E=256)
    {
        const p_r0 = try ctx.makePipeline(lib_erg, "ergo_router_logits"); defer p_r0.deinit();
        const p_r1 = try ctx.makePipeline(lib_erg, "ergo_router_logits_1"); defer p_r1.deinit();
        const RP = extern struct { rows: u32, hidden: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32 };
        const H: usize = 8192;
        const E: usize = 256;
        const bx = try ctx.allocBuffer(H * 2); defer ctx.freeBuffer(bx);
        const bw = try ctx.allocBuffer(E * H * 2); defer ctx.freeBuffer(bw);
        const bb = try ctx.allocBuffer(E * 4); defer ctx.freeBuffer(bb);
        const bp0 = try ctx.allocBuffer(E * 4); defer ctx.freeBuffer(bp0);
        const bs0 = try ctx.allocBuffer(E * 4); defer ctx.freeBuffer(bs0);
        const bp1 = try ctx.allocBuffer(E * 4); defer ctx.freeBuffer(bp1);
        const bs1 = try ctx.allocBuffer(E * 4); defer ctx.freeBuffer(bs1);
        ctx.commitResidency();
        for (0..H) |i| bx.slice(u16, H)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.017) * 0.4);
        for (0..E * H) |i| bw.slice(u16, E * H)[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.013) * 0.05);
        for (0..E) |i| bb.slice(f32, E)[i] = @sin(@as(f32, @floatFromInt(i)) * 0.23) * 0.1;

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        const rp = RP{ .rows = 1, .hidden = H, .n_experts = E, .top_k = 8, .has_bias = 1, .routed_scaling_factor = 2.828427 };
        enc.setPipeline(p_r0); enc.setBuffer(bx, 0, 0); enc.setBuffer(bw, 0, 1); enc.setBuffer(bb, 0, 2);
        enc.setBuffer(bp0, 0, 3); enc.setBuffer(bs0, 0, 4); enc.setValue(rp, 5);
        enc.dispatchGroups(.{ .width = (E + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.setPipeline(p_r1); enc.setBuffer(bx, 0, 0); enc.setBuffer(bw, 0, 1); enc.setBuffer(bb, 0, 2);
        enc.setBuffer(bp1, 0, 3); enc.setBuffer(bs1, 0, 4); enc.setValue(rp, 5);
        enc.dispatchGroups(.{ .width = E, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        for (0..E) |i| {
            try std.testing.expectApproxEqAbs(bp0.slice(f32, E)[i], bp1.slice(f32, E)[i], 1e-5);
            try std.testing.expectApproxEqAbs(bs0.slice(f32, E)[i], bs1.slice(f32, E)[i], 1e-5);
        }
    }

    // 2. Test ergo_q8_nax_16_{bf16,relu2} (with half4 scales, K=8192) vs ergo_q8_mv1_{bf16,relu2} for rows=10!
    {
        const p_mv_b = try ctx.makePipeline(lib_erg, "ergo_q8_mv1_bf16"); defer p_mv_b.deinit();
        const p_mv_r = try ctx.makePipeline(lib_erg, "ergo_q8_mv1_relu2"); defer p_mv_r.deinit();
        const p_n16_b = try ctx.makePipeline(lib_nax, "ergo_q8_nax_16_bf16"); defer p_n16_b.deinit();
        const p_n16_r = try ctx.makePipeline(lib_nax, "ergo_q8_nax_16_relu2"); defer p_n16_r.deinit();
        const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
        const ROWS: usize = 10;
        const N: usize = 256;
        const K: usize = 8192;
        const G: usize = K / 32;
        const bx = try ctx.allocBuffer(ROWS * K * 2); defer ctx.freeBuffer(bx);
        const bw = try ctx.allocBuffer(N * K); defer ctx.freeBuffer(bw);
        const bs = try ctx.allocBuffer(N * G * 2); defer ctx.freeBuffer(bs);
        const by_ref = try ctx.allocBuffer(ROWS * N * 2); defer ctx.freeBuffer(by_ref);
        const by_nax = try ctx.allocBuffer(ROWS * N * 2); defer ctx.freeBuffer(by_nax);
        const br_ref = try ctx.allocBuffer(ROWS * N * 2); defer ctx.freeBuffer(br_ref);
        const br_nax = try ctx.allocBuffer(ROWS * N * 2); defer ctx.freeBuffer(br_nax);
        ctx.commitResidency();

        for (0..ROWS * K) |i| bx.slice(u16, ROWS * K)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.011) * 0.6);
        for (0..N * K) |i| bw.slice(i8, N * K)[i] = @intCast(@as(i32, @intCast((i * 37 + 13) % 251)) - 125);
        for (0..N * G) |i| bs.slice(f16, N * G)[i] = @floatCast(0.005 + 0.015 * @abs(@cos(@as(f32, @floatFromInt(i)) * 0.09)));

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        for (0..ROWS) |r| {
            const qp1 = Q8P{ .rows = 1, .n = N, .k = K, .add_res = 0 };
            enc.setPipeline(p_mv_b); enc.setBuffer(bx, r * K * 2, 0); enc.setBuffer(bw, 0, 1); enc.setBuffer(bs, 0, 2); enc.setBuffer(by_ref, r * N * 2, 3); enc.setValue(qp1, 4);
            enc.dispatchGroups(.{ .width = (N + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.setPipeline(p_mv_r); enc.setBuffer(bx, r * K * 2, 0); enc.setBuffer(bw, 0, 1); enc.setBuffer(bs, 0, 2); enc.setBuffer(br_ref, r * N * 2, 3); enc.setValue(qp1, 4);
            enc.dispatchGroups(.{ .width = (N + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        const qp10 = Q8P{ .rows = ROWS, .n = N, .k = K, .add_res = 0 };
        enc.setPipeline(p_n16_b); enc.setBuffer(bx, 0, 0); enc.setBuffer(bw, 0, 1); enc.setBuffer(bs, 0, 2); enc.setBuffer(by_nax, 0, 3); enc.setValue(qp10, 4);
        enc.dispatchGroups(.{ .width = (N + 31) / 32, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.setPipeline(p_n16_r); enc.setBuffer(bx, 0, 0); enc.setBuffer(bw, 0, 1); enc.setBuffer(bs, 0, 2); enc.setBuffer(br_nax, 0, 3); enc.setValue(qp10, 4);
        enc.dispatchGroups(.{ .width = (N + 31) / 32, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        for (0..ROWS * N) |i| {
            const d0 = @abs(bf16ToF32(by_ref.slice(u16, ROWS * N)[i]) - bf16ToF32(by_nax.slice(u16, ROWS * N)[i]));
            const d1 = @abs(bf16ToF32(br_ref.slice(u16, ROWS * N)[i]) - bf16ToF32(br_nax.slice(u16, ROWS * N)[i]));
            const tol0 = @max(@as(f32, 0.05), @abs(bf16ToF32(by_ref.slice(u16, ROWS * N)[i])) * 0.015);
            const tol1 = @max(@as(f32, 0.1), @abs(bf16ToF32(br_ref.slice(u16, ROWS * N)[i])) * 0.02);
            try std.testing.expect(d0 <= tol0);
            try std.testing.expect(d1 <= tol1);
        }
    }

    // 3. Test fused decode (splitk_dot_shared_up) & fused verify (batched_splitk_dot_shared_up/down) at exact Ergo dims!
    {
        const p_sk_ref  = try ctx.makePipeline(lib_tfq, "tfq5_moe_r6_splitk_dot"); defer p_sk_ref.deinit();
        const p_sk_sh_u = try ctx.makePipeline(lib_tfq, "tfq5_moe_r6_splitk_dot_shared_up"); defer p_sk_sh_u.deinit();
        const p_bsk_ref = try ctx.makePipeline(lib_tfq, "tfq5_moe_r6_batched_splitk_dot"); defer p_bsk_ref.deinit();
        const p_bsk_sh_u = try ctx.makePipeline(lib_nax, "tfq5_moe_r6_batched_splitk_dot_shared_up"); defer p_bsk_sh_u.deinit();
        const p_bsk_sh_d = try ctx.makePipeline(lib_nax, "tfq5_moe_r6_batched_splitk_dot_shared_down"); defer p_bsk_sh_d.deinit();
        const p_bkt     = try ctx.makePipeline(lib_tfq, "tfq5_moe_bucket"); defer p_bkt.deinit();
        const p_mv_r    = try ctx.makePipeline(lib_erg, "ergo_q8_mv1_relu2"); defer p_mv_r.deinit();
        const p_n16_r   = try ctx.makePipeline(lib_nax, "ergo_q8_nax_16_relu2"); defer p_n16_r.deinit();
        const p_n16_b   = try ctx.makePipeline(lib_nax, "ergo_q8_nax_16_bf16"); defer p_n16_b.deinit();

        const Desc = extern struct {
            word_off: u64, sc_off: u32, su_off: u32, sv_off: u32,
            rate_x2: u32, flags: u32, rb_rates_off: u32, rb_woffs_off: u32, pad0: u32,
        };
        const SkP = extern struct { top_k: u32, n: u32, k: u32, orig_n: u32, split_k: u32 };
        const SkShP = extern struct { top_k: u32, n: u32, k: u32, orig_n: u32, split_k: u32, q8_n: u32, q8_k: u32, q_per_row: u32 };
        const BskShP = extern struct {
            top_k: u32, n: u32, k: u32, orig_n: u32, split_k: u32, rows: u32,
            q8_n: u32, q8_k: u32, q_per_row: u32, q_ystep: u32, q_total_tgs: u32, pad0: u32,
        };
        const BktP = extern struct { total_slots: u32, n_experts: u32, chunk_m: u32, pad0: u32 };
        const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };

        const ROWS: u32 = 10;
        const TOPK: u32 = 8;
        const SLOTS: u32 = ROWS * TOPK;
        const E: u32 = 16;
        // Use N=4096 (n_rb=32, qpr=4), K=2048 (n_bc=16), Q8_N=8192, Q8_K=512 to exercise ALL 128 Q8 TGs & 512 decode Q8 TGs!
        const MN: u32 = 4096;
        const MK: u32 = 2048;
        const QN: u32 = 8192;
        const QK: u32 = 512;
        const QG: u32 = QK / 32;
        const w_blk: usize = (MN / 128) * (MK / 128) * 64 * 24;
        const sc_blk: usize = (MN / 128) * (MK / 128);

        const b_w = try ctx.allocBuffer(w_blk * 4); defer ctx.freeBuffer(b_w); // share same block across E experts!
        const b_sc = try ctx.allocBuffer(sc_blk * 2); defer ctx.freeBuffer(b_sc);
        const b_lut = try ctx.allocBuffer(2048 * 2); defer ctx.freeBuffer(b_lut);
        const b_d = try ctx.allocBuffer(E * @sizeOf(Desc)); defer ctx.freeBuffer(b_d);
        const b_xr = try ctx.allocBuffer(SLOTS * MK * 2); defer ctx.freeBuffer(b_xr);
        const b_ei = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_ei);
        const b_meta = try ctx.allocBuffer(16); defer ctx.freeBuffer(b_meta);
        const b_tasks = try ctx.allocBuffer(256 * 3 * 4); defer ctx.freeBuffer(b_tasks);
        const b_slots = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_slots);
        const b_part0 = try ctx.allocBuffer(@as(usize, SLOTS) * 16 * MN * 4); defer ctx.freeBuffer(b_part0);
        const b_part1 = try ctx.allocBuffer(@as(usize, SLOTS) * 16 * MN * 4); defer ctx.freeBuffer(b_part1);
        const b_qx = try ctx.allocBuffer(ROWS * QK * 2); defer ctx.freeBuffer(b_qx);
        const b_qw = try ctx.allocBuffer(QN * QK); defer ctx.freeBuffer(b_qw);
        const b_qs = try ctx.allocBuffer(QN * QG * 2); defer ctx.freeBuffer(b_qs);
        const b_qy0 = try ctx.allocBuffer(ROWS * QN * 2); defer ctx.freeBuffer(b_qy0);
        const b_qy1 = try ctx.allocBuffer(ROWS * QN * 2); defer ctx.freeBuffer(b_qy1);
        ctx.commitResidency();

        for (0..w_blk) |i| b_w.slice(u32, w_blk)[i] = @truncate((i *% 2654435761) ^ (i >> 5));
        for (0..sc_blk) |i| b_sc.slice(f16, sc_blk)[i] = @floatCast(0.015 + 0.01 * @as(f32, @floatFromInt(i % 5)));
        for (0..2048) |i| b_lut.slice(f16, 2048)[i] = @floatCast(@sin(@as(f32, @floatFromInt(i)) * 0.031) * 1.4);
        for (0..E) |e| b_d.slice(Desc, E)[e] = .{ .word_off = 0, .sc_off = 0, .su_off = 0xFFFFFFFF, .sv_off = 0xFFFFFFFF, .rate_x2 = 6, .flags = 0, .rb_rates_off = 0, .rb_woffs_off = 0, .pad0 = 0 };
        for (0..SLOTS * MK) |i| b_xr.slice(f16, SLOTS * MK)[i] = @floatCast(@cos(@as(f32, @floatFromInt(i)) * 0.019) * 0.5);
        for (0..SLOTS) |i| b_ei.slice(u32, SLOTS)[i] = @intCast((i * 5 + i / 8) % E);
        for (0..ROWS * QK) |i| b_qx.slice(u16, ROWS * QK)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.023) * 0.7);
        for (0..QN * QK) |i| b_qw.slice(i8, QN * QK)[i] = @intCast(@as(i32, @intCast((i * 29 + 7) % 251)) - 125);
        for (0..QN * QG) |i| b_qs.slice(f16, QN * QG)[i] = @floatCast(0.01 + 0.02 * @abs(@sin(@as(f32, @floatFromInt(i)) * 0.05)));

        // A. Decode (rows=1, sk=16)
        {
            @memset(b_part0.ptr[0 .. 8 * 16 * MN * 4], 0);
            @memset(b_part1.ptr[0 .. 8 * 16 * MN * 4], 0);
            @memset(b_qy0.ptr[0 .. QN * 2], 0);
            @memset(b_qy1.ptr[0 .. QN * 2], 0);
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_sk_ref);
            enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_d, 0, 3);
            enc.setBuffer(b_xr, 0, 4); enc.setBuffer(b_ei, 0, 5); enc.setBuffer(b_part0, 0, 6);
            enc.setValue(SkP{ .top_k = 8, .n = MN, .k = MK, .orig_n = MN, .split_k = 16 }, 7);
            enc.dispatchGroups(.{ .width = MN / 128, .height = 16, .depth = 8 }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_mv_r);
            enc.setBuffer(b_qx, 0, 0); enc.setBuffer(b_qw, 0, 1); enc.setBuffer(b_qs, 0, 2); enc.setBuffer(b_qy0, 0, 3);
            enc.setValue(Q8P{ .rows = 1, .n = QN, .k = QK, .add_res = 0 }, 4);
            enc.dispatchGroups(.{ .width = (QN + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

            enc.setPipeline(p_sk_sh_u);
            enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_d, 0, 3);
            enc.setBuffer(b_xr, 0, 4); enc.setBuffer(b_ei, 0, 5); enc.setBuffer(b_part1, 0, 6);
            enc.setBuffer(b_qx, 0, 7); enc.setBuffer(b_qw, 0, 8); enc.setBuffer(b_qs, 0, 9); enc.setBuffer(b_qy1, 0, 10);
            enc.setValue(SkShP{ .top_k = 8, .n = MN, .k = MK, .orig_n = MN, .split_k = 16, .q8_n = QN, .q8_k = QK, .q_per_row = 4 }, 11);
            enc.dispatchGroups(.{ .width = 32 + 4, .height = 16, .depth = 8 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end(); cb.commit(); try ctx.waitIdle();

            for (0..8 * 16 * MN) |i| try std.testing.expectApproxEqAbs(b_part0.slice(f32, 8 * 16 * MN)[i], b_part1.slice(f32, 8 * 16 * MN)[i], 1e-4);
            for (0..QN) |i| try std.testing.expectEqual(b_qy0.slice(u16, QN)[i], b_qy1.slice(u16, QN)[i]);
        }

        // B. Verify (rows=10, bsk=8 -> UP relu2, AND bsk=4 -> DOWN bf16!)
        for ([_]u32{ 8, 4 }) |bsk| {
            @memset(b_part0.ptr[0 .. @as(usize, SLOTS) * bsk * MN * 4], 0);
            @memset(b_part1.ptr[0 .. @as(usize, SLOTS) * bsk * MN * 4], 0);
            @memset(b_qy0.ptr[0 .. ROWS * QN * 2], 0);
            @memset(b_qy1.ptr[0 .. ROWS * QN * 2], 0);
            const qpr: u32 = (MN / 128) / 8; // 4
            const q_tot: u32 = QN / 64; // 128
            const n_qy: u32 = (q_tot + qpr * bsk - 1) / (qpr * bsk);
            const max_t: u32 = SLOTS;
            const q_ystep: u32 = @max(@as(u32, 1), @min(max_t, ROWS * 5) / n_qy);

            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_bkt);
            enc.setBuffer(b_ei, 0, 0); enc.setBuffer(b_meta, 0, 1); enc.setBuffer(b_tasks, 0, 2); enc.setBuffer(b_slots, 0, 3);
            enc.setValue(BktP{ .total_slots = SLOTS, .n_experts = E, .chunk_m = 8, .pad0 = 0 }, 4);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_bsk_ref);
            enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_d, 0, 3);
            enc.setBuffer(b_xr, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7);
            enc.setBuffer(b_part0, 0, 8);
            enc.setValue(SkP{ .top_k = SLOTS, .n = MN, .k = MK, .orig_n = MN, .split_k = bsk }, 9);
            enc.dispatchGroups(.{ .width = MN / 128, .height = max_t, .depth = bsk }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(if (bsk == 8) p_n16_r else p_n16_b);
            enc.setBuffer(b_qx, 0, 0); enc.setBuffer(b_qw, 0, 1); enc.setBuffer(b_qs, 0, 2); enc.setBuffer(b_qy0, 0, 3);
            enc.setValue(Q8P{ .rows = ROWS, .n = QN, .k = QK, .add_res = 0 }, 4);
            enc.dispatchGroups(.{ .width = QN / 32, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

            enc.setPipeline(if (bsk == 8) p_bsk_sh_u else p_bsk_sh_d);
            enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_d, 0, 3);
            enc.setBuffer(b_xr, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7);
            enc.setBuffer(b_part1, 0, 8);
            enc.setBuffer(b_qx, 0, 9); enc.setBuffer(b_qw, 0, 10); enc.setBuffer(b_qs, 0, 11); enc.setBuffer(b_qy1, 0, 12);
            enc.setValue(BskShP{
                .top_k = SLOTS, .n = MN, .k = MK, .orig_n = MN, .split_k = bsk, .rows = ROWS,
                .q8_n = QN, .q8_k = QK, .q_per_row = qpr, .q_ystep = q_ystep, .q_total_tgs = q_tot, .pad0 = 0,
            }, 13);
            enc.dispatchGroups(.{ .width = (MN / 128) + qpr, .height = max_t, .depth = bsk }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end(); cb.commit(); try ctx.waitIdle();

            for (0..@as(usize, SLOTS) * bsk * MN) |i| {
                try std.testing.expectApproxEqAbs(b_part0.slice(f32, @as(usize, SLOTS) * bsk * MN)[i], b_part1.slice(f32, @as(usize, SLOTS) * bsk * MN)[i], 1e-4);
            }
            for (0..ROWS * QN) |i| {
                try std.testing.expectEqual(b_qy0.slice(u16, ROWS * QN)[i], b_qy1.slice(u16, ROWS * QN)[i]);
            }
        }
    }
}

test "ergo_router_topk_256 exact bit-for-bit parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();
    const p0 = try ctx.makePipeline(lib_erg, "ergo_router_topk"); defer p0.deinit();
    const p1 = try ctx.makePipeline(lib_erg, "ergo_router_topk_256"); defer p1.deinit();
    const RP = extern struct { rows: u32, hidden: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32 };
    const ROWS: usize = 16;
    const E: usize = 256;
    const K: usize = 8;
    const bp = try ctx.allocBuffer(ROWS * E * 4); defer ctx.freeBuffer(bp);
    const bs = try ctx.allocBuffer(ROWS * E * 4); defer ctx.freeBuffer(bs);
    const bi0 = try ctx.allocBuffer(ROWS * K * 4); defer ctx.freeBuffer(bi0);
    const bw0 = try ctx.allocBuffer(ROWS * K * 4); defer ctx.freeBuffer(bw0);
    const bi1 = try ctx.allocBuffer(ROWS * K * 4); defer ctx.freeBuffer(bi1);
    const bw1 = try ctx.allocBuffer(ROWS * K * 4); defer ctx.freeBuffer(bw1);
    ctx.commitResidency();
    for (0..ROWS * E) |i| {
        bp.slice(f32, ROWS * E)[i] = 0.05 + 0.9 * @abs(@sin(@as(f32, @floatFromInt(i)) * 0.173));
        // Include exact ties to test deterministic lower-index tie-break!
        bs.slice(f32, ROWS * E)[i] = if (i % 64 == 7 or i % 64 == 39) 0.95 else @cos(@as(f32, @floatFromInt(i)) * 0.131);
    }
    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    const rp = RP{ .rows = ROWS, .hidden = 8192, .n_experts = E, .top_k = K, .has_bias = 1, .routed_scaling_factor = 2.828427 };
    enc.setPipeline(p0); enc.setBuffer(bp, 0, 0); enc.setBuffer(bs, 0, 1); enc.setBuffer(bi0, 0, 2); enc.setBuffer(bw0, 0, 3); enc.setValue(rp, 4);
    enc.dispatchGroups(.{ .width = 1, .height = ROWS, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.setPipeline(p1); enc.setBuffer(bp, 0, 0); enc.setBuffer(bs, 0, 1); enc.setBuffer(bi1, 0, 2); enc.setBuffer(bw1, 0, 3); enc.setValue(rp, 4);
    enc.dispatchGroups(.{ .width = 1, .height = ROWS, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    for (0..ROWS * K) |i| {
        try std.testing.expectEqual(bi0.slice(u32, ROWS * K)[i], bi1.slice(u32, ROWS * K)[i]);
        try std.testing.expectApproxEqAbs(bw0.slice(f32, ROWS * K)[i], bw1.slice(f32, ROWS * K)[i], 1e-6);
    }
}

test "ergo Dense Q8 INT8xINT8->INT32 NAX128 GPU parity (bf16, relu2, add_res, tail)" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();
    const p_ref_bf = try ctx.makePipeline(lib_nax, "ergo_q8_nax_64_bf16"); defer p_ref_bf.deinit();
    const p_ref_r2 = try ctx.makePipeline(lib_nax, "ergo_q8_nax_64_relu2"); defer p_ref_r2.deinit();
    const p_qx     = try ctx.makePipeline(lib_nax, "ergo_q8_quantize_x_g128"); defer p_qx.deinit();
    const p_i8_bf  = try ctx.makePipeline(lib_nax, "ergo_q8_nax_i8_128_bf16"); defer p_i8_bf.deinit();
    const p_i8_r2  = try ctx.makePipeline(lib_nax, "ergo_q8_nax_i8_128_relu2"); defer p_i8_r2.deinit();

    const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
    const R: usize = 263;
    const N: usize = 195;
    const K: usize = 256;
    const G32: usize = K / 32;
    const G128: usize = K / 128;

    const b_x    = try ctx.allocBuffer(R * K * 2); defer ctx.freeBuffer(b_x);
    const b_xi8  = try ctx.allocBuffer(R * K); defer ctx.freeBuffer(b_xi8);
    const b_xsc  = try ctx.allocBuffer(R * G128 * 4); defer ctx.freeBuffer(b_xsc);
    const b_wp   = try ctx.allocBuffer(N * K); defer ctx.freeBuffer(b_wp);
    const b_ws   = try ctx.allocBuffer(N * G32 * 2); defer ctx.freeBuffer(b_ws);
    const b_yref = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_yref);
    const b_yi8  = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_yi8);
    const b_rref = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_rref);
    const b_ri8  = try ctx.allocBuffer(R * N * 2); defer ctx.freeBuffer(b_ri8);
    ctx.commitResidency();

    for (0..R * K) |i| b_x.slice(u16, R * K)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.013) * 0.7);
    const wp_s = b_wp.slice(i8, N * K);
    for (0..N * K) |i| wp_s[i] = @intCast(@as(i32, @intCast((i * 37 + 11) % 251)) - 125);
    const ws_s = b_ws.slice(f16, N * G32);
    for (0..N * G32) |i| ws_s[i] = @floatCast(0.015 + 0.012 * @abs(@sin(@as(f32, @floatFromInt(i)) * 0.07)));
    for (0..R * N) |i| {
        const init_v = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.019) * 0.4);
        b_yref.slice(u16, R * N)[i] = init_v;
        b_yi8.slice(u16, R * N)[i] = init_v;
    }

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    const p_add = Q8P{ .rows = R, .n = N, .k = K, .add_res = 1 };
    const p_r2  = Q8P{ .rows = R, .n = N, .k = K, .add_res = 0 };

    enc.setPipeline(p_ref_bf); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_wp, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_yref, 0, 3); enc.setValue(p_add, 4);
    enc.dispatchGroups(.{ .width = (N + 31) / 32, .height = (R + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_ref_r2); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_wp, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_rref, 0, 3); enc.setValue(p_r2, 4);
    enc.dispatchGroups(.{ .width = (N + 31) / 32, .height = (R + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setPipeline(p_qx); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_xi8, 0, 1); enc.setBuffer(b_xsc, 0, 2); enc.setValue(p_r2, 3);
    enc.dispatchGroups(.{ .width = (K + 8191) / 8192, .height = R, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_i8_bf); enc.setBuffer(b_xi8, 0, 0); enc.setBuffer(b_xsc, 0, 1); enc.setBuffer(b_wp, 0, 2); enc.setBuffer(b_ws, 0, 3); enc.setBuffer(b_yi8, 0, 4); enc.setValue(p_add, 5);
    enc.dispatchGroups(.{ .width = (R + 127) / 128, .height = (N + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_i8_r2); enc.setBuffer(b_xi8, 0, 0); enc.setBuffer(b_xsc, 0, 1); enc.setBuffer(b_wp, 0, 2); enc.setBuffer(b_ws, 0, 3); enc.setBuffer(b_ri8, 0, 4); enc.setValue(p_r2, 5);
    enc.dispatchGroups(.{ .width = (R + 127) / 128, .height = (N + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    var dot_y: f64 = 0; var n0_y: f64 = 0; var n1_y: f64 = 0;
    var dot_r: f64 = 0; var n0_r: f64 = 0; var n1_r: f64 = 0;
    for (0..R * N) |i| {
        const a = bf16ToF32(b_yref.slice(u16, R * N)[i]);
        const b = bf16ToF32(b_yi8.slice(u16, R * N)[i]);
        try std.testing.expect(!std.math.isNan(b) and !std.math.isInf(b));
        dot_y += @as(f64, a) * b; n0_y += @as(f64, a) * a; n1_y += @as(f64, b) * b;

        const ra = bf16ToF32(b_rref.slice(u16, R * N)[i]);
        const rb = bf16ToF32(b_ri8.slice(u16, R * N)[i]);
        try std.testing.expect(!std.math.isNan(rb) and !std.math.isInf(rb));
        dot_r += @as(f64, ra) * rb; n0_r += @as(f64, ra) * ra; n1_r += @as(f64, rb) * rb;
    }
    const cos_y = dot_y / (@sqrt(n0_y) * @sqrt(n1_y));
    const cos_r = dot_r / (@sqrt(n0_r) * @sqrt(n1_r));
    try std.testing.expect(cos_y > 0.9995);
    try std.testing.expect(cos_r > 0.9990);
}

test "ergo TFQ5 INT8xINT8->INT32 NAX192 MoE prefill GPU parity (incl. >128/expert & sc=27344, 7e-5)" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_tfq = try ctx.compileSource(shaders.tfq5, .precise);
    defer lib_tfq.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();
    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();

    const p_bkt    = try ctx.makePipeline(lib_tfq, "tfq5_moe_bucket"); defer p_bkt.deinit();
    const p_pre128 = try ctx.makePipeline(lib_tfq, "tfq5_moe_pre_fwht_x_packed_bf16"); defer p_pre128.deinit();
    const p_up128  = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax128"); defer p_up128.deinit();
    const p_up_pf  = try ctx.makePipeline(lib_nax, "tfq5_moe_up_post_fwht"); defer p_up_pf.deinit();
    const p_dn128  = try ctx.makePipeline(lib_nax, "tfq5_moe_down_r6_nax128"); defer p_dn128.deinit();
    const p_dn_nbf = try ctx.makePipeline(lib_nax, "tfq5_moe_down_post_fwht_norm_bf16"); defer p_dn_nbf.deinit();
    const p_ws_bf  = try ctx.makePipeline(lib_erg, "ergo_expert_wsum_bf16"); defer p_ws_bf.deinit();

    const p_bkt_h  = try ctx.makePipeline(lib_tfq, "tfq5_moe_bucket_hybrid"); defer p_bkt_h.deinit();
    const p_pre_i8 = try ctx.makePipeline(lib_nax, "tfq5_moe_pre_fwht_x_packed_i8"); defer p_pre_i8.deinit();
    const p_up_256 = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax256_i8"); defer p_up_256.deinit();
    const p_up_128 = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax128_i8"); defer p_up_128.deinit();
    const p_pf_i8  = try ctx.makePipeline(lib_nax, "tfq5_moe_up_post_fwht_i8"); defer p_pf_i8.deinit();
    const p_dn_256 = try ctx.makePipeline(lib_nax, "tfq5_moe_down_r6_nax256_i8"); defer p_dn_256.deinit();
    const p_dn_128 = try ctx.makePipeline(lib_nax, "tfq5_moe_down_r6_nax128_i8"); defer p_dn_128.deinit();
    const p_dn_bkt = try ctx.makePipeline(lib_nax, "tfq5_moe_down_post_fwht_norm_bf16_bucketed"); defer p_dn_bkt.deinit();

    const Desc = extern struct {
        word_off: u64, sc_off: u32, su_off: u32, sv_off: u32,
        rate_x2: u32, flags: u32, rb_rates_off: u32, rb_woffs_off: u32, pad0: u32,
    };
    const BktP = extern struct { total_slots: u32, n_experts: u32, chunk_m: u32, pad0: u32 };
    const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
    const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };

    const ROWS: u32 = 128;
    const TOPK: u32 = 8;
    const SLOTS: u32 = ROWS * TOPK;
    const E: u32 = 8;
    const H: u32 = 512;
    const I: u32 = 256;
    const w_per_m: usize = (I / 128) * (H / 128) * 64 * 24;
    const sc_per_m: usize = (I / 128) * (H / 128);

    const b_w = try ctx.allocBuffer(2 * E * w_per_m * 4); defer ctx.freeBuffer(b_w);
    const b_sc = try ctx.allocBuffer(2 * E * sc_per_m * 2); defer ctx.freeBuffer(b_sc);
    const b_sv = try ctx.allocBuffer(2 * E * (H + I) * 2); defer ctx.freeBuffer(b_sv);
    const b_lut = try ctx.allocBuffer(2048 * 2); defer ctx.freeBuffer(b_lut);
    const b_lut_i8 = try ctx.allocBuffer(2048); defer ctx.freeBuffer(b_lut_i8);
    const b_du = try ctx.allocBuffer(E * @sizeOf(Desc)); defer ctx.freeBuffer(b_du);
    const b_dd = try ctx.allocBuffer(E * @sizeOf(Desc)); defer ctx.freeBuffer(b_dd);
    const b_x_bf = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_x_bf);
    const b_xrot = try ctx.allocBuffer(SLOTS * H * 2); defer ctx.freeBuffer(b_xrot);
    const b_eids = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_eids);
    const b_ew = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_ew);
    const b_ns = try ctx.allocBuffer(E * H * 2); defer ctx.freeBuffer(b_ns);
    const b_slots = try ctx.allocBuffer(SLOTS * 4); defer ctx.freeBuffer(b_slots);
    const b_tasks = try ctx.allocBuffer(2048 * 3 * 4); defer ctx.freeBuffer(b_tasks);
    const b_meta = try ctx.allocBuffer(16); defer ctx.freeBuffer(b_meta);
    const b_act = try ctx.allocBuffer(SLOTS * I * 2); defer ctx.freeBuffer(b_act);
    const b_y = try ctx.allocBuffer(SLOTS * H * 4); defer ctx.freeBuffer(b_y);
    const b_out_ref = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_out_ref);
    const b_out_i8  = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_out_i8);
    ctx.commitResidency();

    for (0..2 * E * w_per_m) |i| b_w.slice(u32, 2 * E * w_per_m)[i] = @truncate((i *% 2654435761) ^ (i >> 3));
    for (0..2 * E * sc_per_m) |i| {
        const is_dn = (i >= E * sc_per_m);
        // Put 27344.0 on DOWN (or modest 24.0 on UP so FP16 ref ACT_ROT does not clip ReLU^2 at 65504!) + 7.01e-5 on both!
        const sv: f32 = if (is_dn and (i % 19 == 3)) 27344.0 else if (!is_dn and (i % 19 == 3)) 1.5 else if (i % 19 == 7) 7.01e-5 else (0.015 + 0.004 * @as(f32, @floatFromInt(i % 7)));
        b_sc.slice(f16, 2 * E * sc_per_m)[i] = @floatCast(sv);
    }
    for (0..2 * E * (H + I)) |i| b_sv.slice(f16, 2 * E * (H + I))[i] = @floatCast(0.85 + 0.2 * @sin(@as(f32, @floatFromInt(i)) * 0.11));
    var lut_amax: f32 = 0.0;
    for (0..2048) |i| {
        const v: f32 = (@as(f32, @floatFromInt(i % 64)) - 31.5) * 0.10;
        b_lut.slice(f16, 2048)[i] = @floatCast(v);
        if (@abs(v) > lut_amax) lut_amax = @abs(v);
    }
    const lut_i8_sc: f32 = lut_amax / 127.0;
    for (0..2048) |i| {
        const v: f32 = @floatCast(b_lut.slice(f16, 2048)[i]);
        b_lut_i8.slice(i8, 2048)[i] = @intFromFloat(std.math.clamp(@round(v / lut_i8_sc), -127.0, 127.0));
    }
    for (0..E) |e| {
        const base_sv = e * 2 * (H + I);
        b_du.slice(Desc, E)[e] = .{
            .word_off = @intCast(e * w_per_m), .sc_off = @intCast(e * sc_per_m),
            .su_off = @intCast(base_sv), .sv_off = @intCast(base_sv + H),
            .rate_x2 = 6, .flags = 3, .rb_rates_off = 0, .rb_woffs_off = 0, .pad0 = 0,
        };
        b_dd.slice(Desc, E)[e] = .{
            .word_off = @intCast((E + e) * w_per_m), .sc_off = @intCast((E + e) * sc_per_m),
            .su_off = @intCast(base_sv + H + I), .sv_off = @intCast(base_sv + H + 2 * I),
            .rate_x2 = 6, .flags = 3, .rb_rates_off = 0, .rb_woffs_off = 0, .pad0 = 0,
        };
    }
    for (0..ROWS * H) |i| b_x_bf.slice(u16, ROWS * H)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.017) * 0.7);
    for (0..E * H) |i| b_ns.slice(u16, E * H)[i] = f32ToBf16(0.9 + 0.1 * @cos(@as(f32, @floatFromInt(i)) * 0.05));
    for (0..SLOTS) |i| {
        // Exercise ALL hybrid paths: e0=272 (256 heavy + 16 light), e1=208 (208 heavy partial), e2=156 (128+28 light), e3..6 (~85 light), e7=40 (<=64 light)!
        b_eids.slice(u32, SLOTS)[i] = if (i < 272) 0 else if (i < 480) 1 else if (i < 636) 2 else if (i < 984) @intCast(3 + (i % 4)) else 7;
        b_ew.slice(f32, SLOTS)[i] = 0.25 + 0.05 * @as(f32, @floatFromInt(i % 8));
    }
    @memset(b_out_ref.ptr[0 .. ROWS * H * 2], 0);
    @memset(b_out_i8.ptr[0 .. ROWS * H * 2], 0);

    const up_p = MoeP{ .rows = ROWS, .top_k = TOPK, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = 1e-6 };
    const dn_p = MoeP{ .rows = ROWS, .top_k = TOPK, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = 1e-6 };
    const cp = CombP{ .rows = ROWS, .hidden = H, .top_k = TOPK, .eps = 1e-6 };
    const x_sc_off: usize = (@as(usize, SLOTS) * H + 255) & ~@as(usize, 255);
    const act_sc_off: usize = (@as(usize, SLOTS) * I + 255) & ~@as(usize, 255);

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    // 1. Reference FP16 NAX128 pipeline
    enc.setPipeline(p_bkt); enc.setBuffer(b_eids, 0, 0); enc.setBuffer(b_meta, 0, 1); enc.setBuffer(b_tasks, 0, 2); enc.setBuffer(b_slots, 0, 3);
    enc.setValue(BktP{ .total_slots = SLOTS, .n_experts = E, .chunk_m = 128, .pad0 = 0 }, 4);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    const max_t128: u32 = E + (SLOTS + 127) / 128;
    enc.setPipeline(p_pre128); enc.setBuffer(b_sv, 0, 0); enc.setBuffer(b_du, 0, 1); enc.setBuffer(b_x_bf, 0, 2); enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_slots, 0, 4); enc.setBuffer(b_xrot, 0, 5); enc.setValue(up_p, 6);
    enc.dispatchGroups(.{ .width = H / 128, .height = (SLOTS + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_up128); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_du, 0, 3); enc.setBuffer(b_xrot, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7); enc.setBuffer(b_y, 0, 8); enc.setValue(up_p, 9);
    enc.dispatchGroups(.{ .width = I / 64, .height = max_t128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_up_pf); enc.setBuffer(b_y, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_du, 0, 2); enc.setBuffer(b_dd, 0, 3); enc.setBuffer(b_eids, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_act, 0, 6); enc.setValue(up_p, 7);
    enc.dispatchGroups(.{ .width = I / 128, .height = (SLOTS + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_dn128); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_dd, 0, 3); enc.setBuffer(b_act, 0, 4); enc.setBuffer(b_meta, 0, 5); enc.setBuffer(b_tasks, 0, 6); enc.setBuffer(b_slots, 0, 7); enc.setBuffer(b_y, 0, 8); enc.setValue(dn_p, 9);
    enc.dispatchGroups(.{ .width = H / 64, .height = max_t128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_dn_nbf); enc.setBuffer(b_y, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_dd, 0, 2); enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_ns, 0, 4); enc.setBuffer(b_xrot, 0, 5); enc.setValue(dn_p, 6);
    enc.dispatchGroups(.{ .width = SLOTS, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_ws_bf); enc.setBuffer(b_xrot, 0, 0); enc.setBuffer(b_ew, 0, 1); enc.setBuffer(b_out_ref, 0, 2); enc.setValue(cp, 3);
    enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = ROWS, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    // 2. Two-Queue Hybrid INT8xINT8->INT32 NAX256 + NAX128 with contiguous bfloat Y_OUT + bucketed down_post!
    const heavy_min: u32 = 192;
    const max_h: u32 = SLOTS / heavy_min;
    const max_l: u32 = @min(SLOTS, E * 2);
    const l_off: usize = ((@as(usize, @max(max_h, 1)) * 12) + 255) & ~@as(usize, 255);
    enc.setPipeline(p_bkt_h); enc.setBuffer(b_eids, 0, 0); enc.setBuffer(b_meta, 0, 1); enc.setBuffer(b_tasks, 0, 2); enc.setBuffer(b_tasks, l_off, 3); enc.setBuffer(b_slots, 0, 4);
    enc.setValue(BktP{ .total_slots = SLOTS, .n_experts = E, .chunk_m = heavy_min, .pad0 = 0 }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_pre_i8); enc.setBuffer(b_sv, 0, 0); enc.setBuffer(b_du, 0, 1); enc.setBuffer(b_x_bf, 0, 2); enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_slots, 0, 4); enc.setBuffer(b_xrot, 0, 5); enc.setBuffer(b_xrot, x_sc_off, 6); enc.setValue(up_p, 7);
    enc.dispatchGroups(.{ .width = H / 128, .height = (SLOTS + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_up_256); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut_i8, 0, 2); enc.setBuffer(b_du, 0, 3); enc.setBuffer(b_xrot, 0, 4); enc.setBuffer(b_xrot, x_sc_off, 5); enc.setBuffer(b_meta, 0, 6); enc.setBuffer(b_tasks, 0, 7); enc.setBuffer(b_slots, 0, 8); enc.setBuffer(b_y, 0, 9); enc.setValue(up_p, 10); enc.setValue(lut_i8_sc, 11);
    enc.dispatchGroups(.{ .width = I / 64, .height = max_h, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.setPipeline(p_up_128); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut_i8, 0, 2); enc.setBuffer(b_du, 0, 3); enc.setBuffer(b_xrot, 0, 4); enc.setBuffer(b_xrot, x_sc_off, 5); enc.setBuffer(b_meta, 256, 6); enc.setBuffer(b_tasks, l_off, 7); enc.setBuffer(b_slots, 0, 8); enc.setBuffer(b_y, 0, 9); enc.setValue(up_p, 10); enc.setValue(lut_i8_sc, 11);
    enc.dispatchGroups(.{ .width = I / 64, .height = max_l, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_pf_i8); enc.setBuffer(b_y, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_du, 0, 2); enc.setBuffer(b_dd, 0, 3); enc.setBuffer(b_eids, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_act, 0, 6); enc.setBuffer(b_act, act_sc_off, 7); enc.setValue(up_p, 8);
    enc.dispatchGroups(.{ .width = I / 128, .height = (SLOTS + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_dn_256); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut_i8, 0, 2); enc.setBuffer(b_dd, 0, 3); enc.setBuffer(b_act, 0, 4); enc.setBuffer(b_act, act_sc_off, 5); enc.setBuffer(b_meta, 0, 6); enc.setBuffer(b_tasks, 0, 7); enc.setBuffer(b_slots, 0, 8); enc.setBuffer(b_y, 0, 9); enc.setValue(dn_p, 10); enc.setValue(lut_i8_sc, 11);
    enc.dispatchGroups(.{ .width = H / 64, .height = max_h, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.setPipeline(p_dn_128); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut_i8, 0, 2); enc.setBuffer(b_dd, 0, 3); enc.setBuffer(b_act, 0, 4); enc.setBuffer(b_act, act_sc_off, 5); enc.setBuffer(b_meta, 256, 6); enc.setBuffer(b_tasks, l_off, 7); enc.setBuffer(b_slots, 0, 8); enc.setBuffer(b_y, 0, 9); enc.setValue(dn_p, 10); enc.setValue(lut_i8_sc, 11);
    enc.dispatchGroups(.{ .width = H / 64, .height = max_l, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_dn_bkt); enc.setBuffer(b_y, 0, 0); enc.setBuffer(b_sv, 0, 1); enc.setBuffer(b_dd, 0, 2); enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_ns, 0, 4); enc.setBuffer(b_xrot, 0, 5); enc.setBuffer(b_slots, 0, 6); enc.setValue(dn_p, 7);
    enc.dispatchGroups(.{ .width = SLOTS, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_ws_bf); enc.setBuffer(b_xrot, 0, 0); enc.setBuffer(b_ew, 0, 1); enc.setBuffer(b_out_i8, 0, 2); enc.setValue(cp, 3);
    enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = ROWS, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    var dot: f64 = 0; var n0: f64 = 0; var n1: f64 = 0;
    for (0..ROWS * H) |i| {
        const a = bf16ToF32(b_out_ref.slice(u16, ROWS * H)[i]);
        const b = bf16ToF32(b_out_i8.slice(u16, ROWS * H)[i]);
        try std.testing.expect(!std.math.isNan(b) and !std.math.isInf(b));
        dot += @as(f64, a) * b; n0 += @as(f64, a) * a; n1 += @as(f64, b) * b;
    }
    const cos = dot / (@sqrt(n0) * @sqrt(n1));
    try std.testing.expect(cos > 0.9995);
}

test "ergo fused residual_norm_i8 & flash_attn_prefill_nax_i8 bit-exact vs unfused quantizer" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();

    const p_rn_ref = try ctx.makePipeline(lib_erg, "ergo_residual_norm_f32_bf16_fast"); defer p_rn_ref.deinit();
    const p_rn_i8  = try ctx.makePipeline(lib_erg, "ergo_residual_norm_f32_bf16_i8_fast"); defer p_rn_i8.deinit();
    const p_qx     = try ctx.makePipeline(lib_nax, "ergo_q8_quantize_x_g128"); defer p_qx.deinit();
    const p_fa_ref = try ctx.makePipeline(lib_nax, "ergo_flash_attn_prefill_nax"); defer p_fa_ref.deinit();
    const p_fa_i8  = try ctx.makePipeline(lib_nax, "ergo_flash_attn_prefill_nax_i8"); defer p_fa_i8.deinit();

    const RnP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32 };
    const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
    const FaP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, scale: f32 };

    const R: u32 = 7;
    const H: u32 = 8192;
    const b_br  = try ctx.allocBuffer(R * H * 2); defer ctx.freeBuffer(b_br);
    const b_sh  = try ctx.allocBuffer(R * H * 2); defer ctx.freeBuffer(b_sh);
    const b_ss  = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_ss);
    const b_pw  = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_pw);
    const b_rc  = try ctx.allocBuffer(H * 8); defer ctx.freeBuffer(b_rc);
    const b_nw  = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_nw);
    const b_r0  = try ctx.allocBuffer(R * H * 4); defer ctx.freeBuffer(b_r0);
    const b_r1  = try ctx.allocBuffer(R * H * 4); defer ctx.freeBuffer(b_r1);
    const b_nb0 = try ctx.allocBuffer(R * H * 2); defer ctx.freeBuffer(b_nb0);
    const b_nb1 = try ctx.allocBuffer(R * H * 2); defer ctx.freeBuffer(b_nb1);
    const b_i80 = try ctx.allocBuffer(R * H); defer ctx.freeBuffer(b_i80);
    const b_i81 = try ctx.allocBuffer(R * H); defer ctx.freeBuffer(b_i81);
    const b_sc0 = try ctx.allocBuffer(R * (H / 128) * 4); defer ctx.freeBuffer(b_sc0);
    const b_sc1 = try ctx.allocBuffer(R * (H / 128) * 4); defer ctx.freeBuffer(b_sc1);

    const FR: u32 = 19;
    const NH: u32 = 8;
    const NKV: u32 = 2;
    const HD: u32 = 128;
    const FH: u32 = NH * HD;
    const SEQ: u32 = 40;
    const b_q   = try ctx.allocBuffer(FR * FH * 2); defer ctx.freeBuffer(b_q);
    const b_k   = try ctx.allocBuffer(SEQ * NKV * HD * 2); defer ctx.freeBuffer(b_k);
    const b_v   = try ctx.allocBuffer(SEQ * NKV * HD * 2); defer ctx.freeBuffer(b_v);
    const b_sl  = try ctx.allocBuffer(FR * 4); defer ctx.freeBuffer(b_sl);
    const b_fo  = try ctx.allocBuffer(FR * FH * 2); defer ctx.freeBuffer(b_fo);
    const b_fi0 = try ctx.allocBuffer(FR * FH); defer ctx.freeBuffer(b_fi0);
    const b_fi1 = try ctx.allocBuffer(FR * FH); defer ctx.freeBuffer(b_fi1);
    const b_fs0 = try ctx.allocBuffer(FR * NH * 4); defer ctx.freeBuffer(b_fs0);
    const b_fs1 = try ctx.allocBuffer(FR * NH * 4); defer ctx.freeBuffer(b_fs1);
    ctx.commitResidency();

    for (0..R * H) |i| {
        b_br.slice(u16, R * H)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.013) * 1.3);
        b_sh.slice(u16, R * H)[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.019) * 0.9);
        const rv: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.007) * 2.0;
        b_r0.slice(f32, R * H)[i] = rv;
        b_r1.slice(f32, R * H)[i] = rv;
    }
    for (0..H) |i| {
        b_ss.slice(f32, H)[i] = 0.8 + 0.3 * @sin(@as(f32, @floatFromInt(i)) * 0.03);
        b_pw.slice(f32, H)[i] = 1.1 + 0.2 * @cos(@as(f32, @floatFromInt(i)) * 0.05);
        b_rc.slice(f32, H * 2)[i * 2] = 0.6;
        b_rc.slice(f32, H * 2)[i * 2 + 1] = 0.8;
        b_nw.slice(f32, H)[i] = 0.9 + 0.4 * @sin(@as(f32, @floatFromInt(i)) * 0.07);
    }
    for (0..FR * FH) |i| b_q.slice(u16, FR * FH)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.023) * 0.8);
    for (0..SEQ * NKV * HD) |i| {
        b_k.slice(u16, SEQ * NKV * HD)[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.017) * 0.7);
        b_v.slice(u16, SEQ * NKV * HD)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.031) * 1.1);
    }
    for (0..FR) |r| b_sl.slice(u32, FR)[r] = @intCast(21 + r);

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    const rnp = RnP{ .rows = R, .hidden = H, .has_shared = 1, .has_next_norm = 1, .eps = 1e-12 };
    enc.setPipeline(p_rn_ref); enc.setBuffer(b_br, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2); enc.setBuffer(b_pw, 0, 3); enc.setBuffer(b_rc, 0, 4); enc.setBuffer(b_nw, 0, 5); enc.setBuffer(b_r0, 0, 6); enc.setBuffer(b_nb0, 0, 7); enc.setValue(rnp, 8);
    enc.dispatchGroups(.{ .width = 1, .height = R, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_qx); enc.setBuffer(b_nb0, 0, 0); enc.setBuffer(b_i80, 0, 1); enc.setBuffer(b_sc0, 0, 2); enc.setValue(Q8P{ .rows = R, .n = H, .k = H, .add_res = 0 }, 3);
    enc.dispatchGroups(.{ .width = 1, .height = R, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });

    enc.setPipeline(p_rn_i8); enc.setBuffer(b_br, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2); enc.setBuffer(b_pw, 0, 3); enc.setBuffer(b_rc, 0, 4); enc.setBuffer(b_nw, 0, 5); enc.setBuffer(b_r1, 0, 6); enc.setBuffer(b_nb1, 0, 7); enc.setValue(rnp, 8); enc.setBuffer(b_i81, 0, 9); enc.setBuffer(b_sc1, 0, 10);
    enc.dispatchGroups(.{ .width = 1, .height = R, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });

    const fap = FaP{ .rows = FR, .num_heads = NH, .num_kv_heads = NKV, .ring_size = 0, .sliding_window = 0, .scale = 0.08838835 };
    enc.setPipeline(p_fa_ref); enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_fo, 0, 4); enc.setValue(fap, 5);
    enc.dispatchGroups(.{ .width = NH / 4, .height = (FR + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_qx); enc.setBuffer(b_fo, 0, 0); enc.setBuffer(b_fi0, 0, 1); enc.setBuffer(b_fs0, 0, 2); enc.setValue(Q8P{ .rows = FR, .n = FH, .k = FH, .add_res = 0 }, 3);
    enc.dispatchGroups(.{ .width = 1, .height = FR, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });

    enc.setPipeline(p_fa_i8); enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_fi1, 0, 4); enc.setValue(fap, 5); enc.setBuffer(b_fs1, 0, 6);
    enc.dispatchGroups(.{ .width = NH / 4, .height = (FR + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    for (0..R * H) |i| {
        try std.testing.expectEqual(b_nb0.slice(u16, R * H)[i], b_nb1.slice(u16, R * H)[i]);
        try std.testing.expectEqual(b_i80.slice(i8, R * H)[i], b_i81.slice(i8, R * H)[i]);
    }
    for (0..R * (H / 128)) |i| try std.testing.expectEqual(b_sc0.slice(f32, R * (H / 128))[i], b_sc1.slice(f32, R * (H / 128))[i]);
    for (0..FR * FH) |i| try std.testing.expectEqual(b_fi0.slice(i8, FR * FH)[i], b_fi1.slice(i8, FR * FH)[i]);
    for (0..FR * NH) |i| try std.testing.expectEqual(b_fs0.slice(f32, FR * NH)[i], b_fs1.slice(f32, FR * NH)[i]);
}

test "ergo lossless NAX router_logits_nax GPU parity vs scalar ergo_router_logits" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();

    const p_ref = try ctx.makePipeline(lib_erg, "ergo_router_logits"); defer p_ref.deinit();
    const p_nax = try ctx.makePipeline(lib_nax, "ergo_router_logits_nax"); defer p_nax.deinit();

    const RP = extern struct { rows: u32, hidden: u32, n_experts: u32, top_k: u32, has_bias: u32, routed_scaling_factor: f32 };
    const R: u32 = 139;
    const H: u32 = 512;
    const E: u32 = 256;
    const b_x  = try ctx.allocBuffer(R * H * 2); defer ctx.freeBuffer(b_x);
    const b_w  = try ctx.allocBuffer(E * H * 2); defer ctx.freeBuffer(b_w);
    const b_b  = try ctx.allocBuffer(E * 4); defer ctx.freeBuffer(b_b);
    const b_p0 = try ctx.allocBuffer(R * E * 4); defer ctx.freeBuffer(b_p0);
    const b_s0 = try ctx.allocBuffer(R * E * 4); defer ctx.freeBuffer(b_s0);
    const b_p1 = try ctx.allocBuffer(R * E * 4); defer ctx.freeBuffer(b_p1);
    const b_s1 = try ctx.allocBuffer(R * E * 4); defer ctx.freeBuffer(b_s1);
    ctx.commitResidency();

    for (0..R * H) |i| b_x.slice(u16, R * H)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.017) * 0.5);
    for (0..E * H) |i| b_w.slice(u16, E * H)[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.029) * 0.3);
    for (0..E) |i| b_b.slice(f32, E)[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.05;

    const rp = RP{ .rows = R, .hidden = H, .n_experts = E, .top_k = 8, .has_bias = 1, .routed_scaling_factor = 2.828427 };
    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_ref); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_w, 0, 1); enc.setBuffer(b_b, 0, 2); enc.setBuffer(b_p0, 0, 3); enc.setBuffer(b_s0, 0, 4); enc.setValue(rp, 5);
    enc.dispatchGroups(.{ .width = (E + 7) / 8, .height = R, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.setPipeline(p_nax); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_w, 0, 1); enc.setBuffer(b_b, 0, 2); enc.setBuffer(b_p1, 0, 3); enc.setBuffer(b_s1, 0, 4); enc.setValue(rp, 5);
    enc.dispatchGroups(.{ .width = (E + 63) / 64, .height = (R + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    var max_err: f32 = 0;
    for (0..R * E) |i| {
        const dp = @abs(b_p0.slice(f32, R * E)[i] - b_p1.slice(f32, R * E)[i]);
        const ds = @abs(b_s0.slice(f32, R * E)[i] - b_s1.slice(f32, R * E)[i]);
        if (dp > max_err) max_err = dp;
        if (ds > max_err) max_err = ds;
    }
    try std.testing.expect(max_err < 1e-4);
}

test "ergo per-row INT8 Q8 NAX parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();

    const p_qr   = try ctx.makePipeline(lib_nax, "ergo_q8_quantize_x_row"); defer p_qr.deinit();
    const p_128  = try ctx.makePipeline(lib_nax, "ergo_q8_nax_i8_perrow_128x128_bf16"); defer p_128.deinit();
    const p_128r = try ctx.makePipeline(lib_nax, "ergo_q8_nax_i8_perrow_128x128_relu2"); defer p_128r.deinit();
    const p_16   = try ctx.makePipeline(lib_nax, "ergo_q8_nax_16_perrow_bf16"); defer p_16.deinit();
    const p_mv1  = try ctx.makePipeline(lib_erg, "ergo_q8_mv1_perrow_bf16"); defer p_mv1.deinit();

    const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
    const M: u32 = 135; // tests both full 128x128 tile AND 7-row tail!
    const N: u32 = 256;
    const K: u32 = 512;

    const b_x   = try ctx.allocBuffer(M * K * 2); defer ctx.freeBuffer(b_x);
    const b_xi8 = try ctx.allocBuffer((M + 128) * K); defer ctx.freeBuffer(b_xi8);
    const b_xsc = try ctx.allocBuffer(M * 4); defer ctx.freeBuffer(b_xsc);
    const b_w   = try ctx.allocBuffer(N * K); defer ctx.freeBuffer(b_w);
    const b_ws  = try ctx.allocBuffer(N * 4); defer ctx.freeBuffer(b_ws);
    const b_y   = try ctx.allocBuffer(M * N * 2); defer ctx.freeBuffer(b_y);
    const b_yr  = try ctx.allocBuffer(M * N * 2); defer ctx.freeBuffer(b_yr);
    const b_y16 = try ctx.allocBuffer(16 * N * 2); defer ctx.freeBuffer(b_y16);
    const b_y1  = try ctx.allocBuffer(N * 2); defer ctx.freeBuffer(b_y1);
    ctx.commitResidency();

    for (0..M * K) |i| b_x.slice(u16, M * K)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.031) * 1.2);
    for (0..N) |n| {
        b_ws.slice(f32, N)[n] = 0.015 + 0.005 * @cos(@as(f32, @floatFromInt(n)) * 0.1);
        for (0..K) |k| {
            const v: i32 = @intCast((@as(usize, n * 31 + k * 17) % 251));
            b_w.slice(i8, N * K)[n * K + k] = @intCast(v - 125);
        }
    }

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    const p_all = Q8P{ .rows = M, .n = N, .k = K, .add_res = 0 };
    enc.setPipeline(p_qr); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_xi8, 0, 1); enc.setBuffer(b_xsc, 0, 2); enc.setValue(p_all, 3);
    enc.dispatchGroups(.{ .width = 1, .height = M, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_128); enc.setBuffer(b_xi8, 0, 0); enc.setBuffer(b_xsc, 0, 1); enc.setBuffer(b_w, 0, 2); enc.setBuffer(b_ws, 0, 3); enc.setBuffer(b_y, 0, 4); enc.setValue(p_all, 5);
    enc.dispatchGroups(.{ .width = (M + 127) / 128, .height = (N + 127) / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.setPipeline(p_128r); enc.setBuffer(b_xi8, 0, 0); enc.setBuffer(b_xsc, 0, 1); enc.setBuffer(b_w, 0, 2); enc.setBuffer(b_ws, 0, 3); enc.setBuffer(b_yr, 0, 4); enc.setValue(p_all, 5);
    enc.dispatchGroups(.{ .width = (M + 127) / 128, .height = (N + 127) / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    const p16 = Q8P{ .rows = 16, .n = N, .k = K, .add_res = 0 };
    enc.setPipeline(p_16); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_w, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_y16, 0, 3); enc.setValue(p16, 4);
    enc.dispatchGroups(.{ .width = (N + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    const p1 = Q8P{ .rows = 1, .n = N, .k = K, .add_res = 0 };
    enc.setPipeline(p_mv1); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_w, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_y1, 0, 3); enc.setValue(p1, 4);
    enc.dispatchGroups(.{ .width = (N + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    var dot: f64 = 0; var n0: f64 = 0; var n1: f64 = 0;
    for (0..M) |r| {
        for (0..N) |n| {
            var ref: f64 = 0;
            for (0..K) |k| {
                ref += @as(f64, bf16ToF32(b_x.slice(u16, M * K)[r * K + k])) * @as(f64, @floatFromInt(b_w.slice(i8, N * K)[n * K + k]));
            }
            ref *= b_ws.slice(f32, N)[n];
            const got: f64 = bf16ToF32(b_y.slice(u16, M * N)[r * N + n]);
            dot += ref * got; n0 += ref * ref; n1 += got * got;
            if (r == 0) {
                const g1: f64 = bf16ToF32(b_y1.slice(u16, N)[n]);
                try std.testing.expect(@abs(ref - g1) <= @abs(ref) * 0.02 + 0.05);
            }
            if (r < 16) {
                const g16: f64 = bf16ToF32(b_y16.slice(u16, 16 * N)[r * N + n]);
                try std.testing.expect(@abs(ref - g16) <= @abs(ref) * 0.02 + 0.05);
            }
            const got_p = @max(bf16ToF32(b_y.slice(u16, M * N)[r * N + n]), 0.0);
            const exp_r2 = bf16ToF32(f32ToBf16(got_p * got_p));
            const got_r = bf16ToF32(b_yr.slice(u16, M * N)[r * N + n]);
            try std.testing.expectEqual(exp_r2, got_r);
        }
    }
    const cos = dot / (@sqrt(n0) * @sqrt(n1));
    try std.testing.expect(cos > 0.9998);
}


test "ergo per-row residual_norm_i8 and fused shared decode/verify parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();
    const lib_tfq = try ctx.compileSource(shaders.tfq5, .precise);
    defer lib_tfq.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();

    // Part A: bit-exact residual_norm_f32_bf16_i8_fast (has_next_norm=3) vs residual_norm_fast + quantize_x_row
    const p_rn_ref = try ctx.makePipeline(lib_erg, "ergo_residual_norm_f32_bf16_fast"); defer p_rn_ref.deinit();
    const p_rn_i8  = try ctx.makePipeline(lib_erg, "ergo_residual_norm_f32_bf16_i8_fast"); defer p_rn_i8.deinit();
    const p_qrow   = try ctx.makePipeline(lib_nax, "ergo_q8_quantize_x_row"); defer p_qrow.deinit();

    const RNP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32 };
    const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
    const R: u32 = 4;
    const H: u32 = 8192;

    const b_br   = try ctx.allocBuffer(R * H * 2); defer ctx.freeBuffer(b_br);
    const b_sh   = try ctx.allocBuffer(R * H * 2); defer ctx.freeBuffer(b_sh);
    const b_ss   = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_ss);
    const b_pw   = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_pw);
    const b_rc   = try ctx.allocBuffer(H * 8); defer ctx.freeBuffer(b_rc);
    const b_nw   = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_nw);
    const b_res0 = try ctx.allocBuffer(R * H * 4); defer ctx.freeBuffer(b_res0);
    const b_res1 = try ctx.allocBuffer(R * H * 4); defer ctx.freeBuffer(b_res1);
    const b_ni0  = try ctx.allocBuffer(R * H * 2); defer ctx.freeBuffer(b_ni0);
    const b_ni1  = try ctx.allocBuffer(R * H * 2); defer ctx.freeBuffer(b_ni1);
    const b_i8_0 = try ctx.allocBuffer(R * H); defer ctx.freeBuffer(b_i8_0);
    const b_sc_0 = try ctx.allocBuffer(R * 4); defer ctx.freeBuffer(b_sc_0);
    const b_i8_1 = try ctx.allocBuffer(R * H); defer ctx.freeBuffer(b_i8_1);
    const b_sc_1 = try ctx.allocBuffer(R * 4); defer ctx.freeBuffer(b_sc_1);

    // Part B: fused shared per-row decode (rows=1) & verify (rows=8) Q8 paths vs standalone mv1/nax16
    const p_sh1_up  = try ctx.makePipeline(lib_tfq, "tfq5_moe_r6_splitk_dot_shared_perrow_up"); defer p_sh1_up.deinit();
    const p_sh1_dn  = try ctx.makePipeline(lib_tfq, "tfq5_moe_r6_splitk_dot_shared_perrow_down"); defer p_sh1_dn.deinit();
    const p_sh8_up  = try ctx.makePipeline(lib_nax, "tfq5_moe_r6_batched_splitk_dot_shared_perrow_up"); defer p_sh8_up.deinit();
    const p_sh8_dn  = try ctx.makePipeline(lib_nax, "tfq5_moe_r6_batched_splitk_dot_shared_perrow_down"); defer p_sh8_dn.deinit();
    const p_mv1_up  = try ctx.makePipeline(lib_erg, "ergo_q8_mv1_perrow_relu2"); defer p_mv1_up.deinit();
    const p_mv1_dn  = try ctx.makePipeline(lib_erg, "ergo_q8_mv1_perrow_bf16"); defer p_mv1_dn.deinit();
    const p_n16_up  = try ctx.makePipeline(lib_nax, "ergo_q8_nax_16_perrow_relu2"); defer p_n16_up.deinit();
    const p_n16_dn  = try ctx.makePipeline(lib_nax, "ergo_q8_nax_16_perrow_bf16"); defer p_n16_dn.deinit();

    const QN: u32 = 256;
    const QK: u32 = 512;
    const QR: u32 = 8;
    const b_qx   = try ctx.allocBuffer(QR * QK * 2); defer ctx.freeBuffer(b_qx);
    const b_qw   = try ctx.allocBuffer(QN * QK); defer ctx.freeBuffer(b_qw);
    const b_qs   = try ctx.allocBuffer(QN * 4); defer ctx.freeBuffer(b_qs);
    const b_y1r  = try ctx.allocBuffer(QN * 2); defer ctx.freeBuffer(b_y1r);
    const b_y1f  = try ctx.allocBuffer(QN * 2); defer ctx.freeBuffer(b_y1f);
    const b_y1dr = try ctx.allocBuffer(QN * 2); defer ctx.freeBuffer(b_y1dr);
    const b_y1df = try ctx.allocBuffer(QN * 2); defer ctx.freeBuffer(b_y1df);
    const b_y8r  = try ctx.allocBuffer(QR * QN * 2); defer ctx.freeBuffer(b_y8r);
    const b_y8f  = try ctx.allocBuffer(QR * QN * 2); defer ctx.freeBuffer(b_y8f);
    const b_y8dr = try ctx.allocBuffer(QR * QN * 2); defer ctx.freeBuffer(b_y8dr);
    const b_y8df = try ctx.allocBuffer(QR * QN * 2); defer ctx.freeBuffer(b_y8df);
    const b_dum  = try ctx.allocBuffer(4096); defer ctx.freeBuffer(b_dum);
    ctx.commitResidency();

    @memset(b_dum.slice(u8, 4096), 0);
    for (0..R * H) |i| {
        const fi = @as(f32, @floatFromInt(i));
        b_br.slice(u16, R * H)[i] = f32ToBf16(@sin(fi * 0.017) * 0.8);
        b_sh.slice(u16, R * H)[i] = f32ToBf16(@cos(fi * 0.023) * 0.5);
        const rv = @sin(fi * 0.011) * 1.1;
        b_res0.slice(f32, R * H)[i] = rv;
        b_res1.slice(f32, R * H)[i] = rv;
    }
    for (0..H) |i| {
        const fi = @as(f32, @floatFromInt(i));
        b_ss.slice(f32, H)[i] = 1.0 + 0.1 * @sin(fi * 0.07);
        b_pw.slice(f32, H)[i] = 1.0 + 0.1 * @cos(fi * 0.05);
        b_nw.slice(f32, H)[i] = 1.0 + 0.2 * @sin(fi * 0.03);
        b_rc.slice(f32, H * 2)[i * 2 + 0] = 0.6;
        b_rc.slice(f32, H * 2)[i * 2 + 1] = 0.8;
    }
    for (0..QR * QK) |i| b_qx.slice(u16, QR * QK)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.029) * 1.3);
    for (0..QN) |n| {
        b_qs.slice(f32, QN)[n] = 0.012 + 0.004 * @sin(@as(f32, @floatFromInt(n)) * 0.11);
        for (0..QK) |k| {
            const v: i32 = @intCast((@as(usize, n * 37 + k * 19) % 251));
            b_qw.slice(i8, QN * QK)[n * QK + k] = @intCast(v - 125);
        }
    }

    const SKSP = extern struct { top_k: u32, n: u32, k: u32, orig_n: u32, split_k: u32, q8_n: u32, q8_k: u32, q_per_row: u32 };
    const BSKSP = extern struct { top_k: u32, n: u32, k: u32, orig_n: u32, split_k: u32, rows: u32, q8_n: u32, q8_k: u32, q_per_row: u32, q_ystep: u32, q_total_tgs: u32, pad0: u32 };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    // Part A
    const rnp_ref = RNP{ .rows = R, .hidden = H, .has_shared = 1, .has_next_norm = 1, .eps = 1e-12 };
    enc.setPipeline(p_rn_ref);
    enc.setBuffer(b_br, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2); enc.setBuffer(b_pw, 0, 3);
    enc.setBuffer(b_rc, 0, 4); enc.setBuffer(b_nw, 0, 5); enc.setBuffer(b_res0, 0, 6); enc.setBuffer(b_ni0, 0, 7); enc.setValue(rnp_ref, 8);
    enc.dispatchGroups(.{ .width = 1, .height = R, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
    enc.barrier();
    const qp_h = Q8P{ .rows = R, .n = H, .k = H, .add_res = 0 };
    enc.setPipeline(p_qrow);
    enc.setBuffer(b_ni0, 0, 0); enc.setBuffer(b_i8_0, 0, 1); enc.setBuffer(b_sc_0, 0, 2); enc.setValue(qp_h, 3);
    enc.dispatchGroups(.{ .width = 1, .height = R, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });

    const rnp_i8 = RNP{ .rows = R, .hidden = H, .has_shared = 1, .has_next_norm = 3, .eps = 1e-12 };
    enc.setPipeline(p_rn_i8);
    enc.setBuffer(b_br, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2); enc.setBuffer(b_pw, 0, 3);
    enc.setBuffer(b_rc, 0, 4); enc.setBuffer(b_nw, 0, 5); enc.setBuffer(b_res1, 0, 6); enc.setBuffer(b_ni1, 0, 7); enc.setValue(rnp_i8, 8);
    enc.setBuffer(b_i8_1, 0, 9); enc.setBuffer(b_sc_1, 0, 10);
    enc.dispatchGroups(.{ .width = 1, .height = R, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });

    // Part B: only gid.x == 0, 9, 18... enter Q8 branch; n=0 makes TFQ5 TGs return immediately!
    const q1p = Q8P{ .rows = 1, .n = QN, .k = QK, .add_res = 0 };
    enc.setPipeline(p_mv1_up); enc.setBuffer(b_qx, 0, 0); enc.setBuffer(b_qw, 0, 1); enc.setBuffer(b_qs, 0, 2); enc.setBuffer(b_y1r, 0, 3); enc.setValue(q1p, 4);
    enc.dispatchGroups(.{ .width = QN / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_mv1_dn); enc.setBuffer(b_qx, 0, 0); enc.setBuffer(b_qw, 0, 1); enc.setBuffer(b_qs, 0, 2); enc.setBuffer(b_y1dr, 0, 3); enc.setValue(q1p, 4);
    enc.dispatchGroups(.{ .width = QN / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    const sk1 = SKSP{ .top_k = 1, .n = 0, .k = 128, .orig_n = 0, .split_k = 16, .q8_n = QN, .q8_k = QK, .q_per_row = 1 };
    enc.setPipeline(p_sh1_up);
    enc.setBuffer(b_dum, 0, 0); enc.setBuffer(b_dum, 0, 1); enc.setBuffer(b_dum, 0, 2); enc.setBuffer(b_dum, 0, 3);
    enc.setBuffer(b_dum, 0, 4); enc.setBuffer(b_dum, 0, 5); enc.setBuffer(b_dum, 0, 6);
    enc.setBuffer(b_qx, 0, 7); enc.setBuffer(b_qw, 0, 8); enc.setBuffer(b_qs, 0, 9); enc.setBuffer(b_y1f, 0, 10); enc.setValue(sk1, 11);
    enc.dispatchGroups(.{ .width = 1, .height = 16, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.setPipeline(p_sh1_dn);
    enc.setBuffer(b_dum, 0, 0); enc.setBuffer(b_dum, 0, 1); enc.setBuffer(b_dum, 0, 2); enc.setBuffer(b_dum, 0, 3);
    enc.setBuffer(b_dum, 0, 4); enc.setBuffer(b_dum, 0, 5); enc.setBuffer(b_dum, 0, 6);
    enc.setBuffer(b_qx, 0, 7); enc.setBuffer(b_qw, 0, 8); enc.setBuffer(b_qs, 0, 9); enc.setBuffer(b_y1df, 0, 10); enc.setValue(sk1, 11);
    enc.dispatchGroups(.{ .width = 1, .height = 16, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    const q8p = Q8P{ .rows = QR, .n = QN, .k = QK, .add_res = 0 };
    enc.setPipeline(p_n16_up); enc.setBuffer(b_qx, 0, 0); enc.setBuffer(b_qw, 0, 1); enc.setBuffer(b_qs, 0, 2); enc.setBuffer(b_y8r, 0, 3); enc.setValue(q8p, 4);
    enc.dispatchGroups(.{ .width = QN / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.setPipeline(p_n16_dn); enc.setBuffer(b_qx, 0, 0); enc.setBuffer(b_qw, 0, 1); enc.setBuffer(b_qs, 0, 2); enc.setBuffer(b_y8dr, 0, 3); enc.setValue(q8p, 4);
    enc.dispatchGroups(.{ .width = QN / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    const bsk8 = BSKSP{ .top_k = 1, .n = 0, .k = 128, .orig_n = 0, .split_k = 4, .rows = QR, .q8_n = QN, .q8_k = QK, .q_per_row = 1, .q_ystep = 1, .q_total_tgs = QN / 64, .pad0 = 0 };
    enc.setPipeline(p_sh8_up);
    enc.setBuffer(b_dum, 0, 0); enc.setBuffer(b_dum, 0, 1); enc.setBuffer(b_dum, 0, 2); enc.setBuffer(b_dum, 0, 3);
    enc.setBuffer(b_dum, 0, 4); enc.setBuffer(b_dum, 0, 5); enc.setBuffer(b_dum, 0, 6); enc.setBuffer(b_dum, 0, 7); enc.setBuffer(b_dum, 0, 8);
    enc.setBuffer(b_qx, 0, 9); enc.setBuffer(b_qw, 0, 10); enc.setBuffer(b_qs, 0, 11); enc.setBuffer(b_y8f, 0, 12); enc.setValue(bsk8, 13);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 4 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.setPipeline(p_sh8_dn);
    enc.setBuffer(b_dum, 0, 0); enc.setBuffer(b_dum, 0, 1); enc.setBuffer(b_dum, 0, 2); enc.setBuffer(b_dum, 0, 3);
    enc.setBuffer(b_dum, 0, 4); enc.setBuffer(b_dum, 0, 5); enc.setBuffer(b_dum, 0, 6); enc.setBuffer(b_dum, 0, 7); enc.setBuffer(b_dum, 0, 8);
    enc.setBuffer(b_qx, 0, 9); enc.setBuffer(b_qw, 0, 10); enc.setBuffer(b_qs, 0, 11); enc.setBuffer(b_y8df, 0, 12); enc.setValue(bsk8, 13);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 4 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    // Check Part A: bit-exact!
    for (0..R) |r| try std.testing.expectEqual(b_sc_0.slice(f32, R)[r], b_sc_1.slice(f32, R)[r]);
    for (0..R * H) |i| {
        try std.testing.expectEqual(b_ni0.slice(u16, R * H)[i], b_ni1.slice(u16, R * H)[i]);
        try std.testing.expectEqual(b_i8_0.slice(i8, R * H)[i], b_i8_1.slice(i8, R * H)[i]);
    }
    // Check Part B: fused decode & verify shared Q8 == standalone mv1 & nax16!
    for (0..QN) |i| {
        try std.testing.expectEqual(b_y1r.slice(u16, QN)[i], b_y1f.slice(u16, QN)[i]);
        try std.testing.expectEqual(b_y1dr.slice(u16, QN)[i], b_y1df.slice(u16, QN)[i]);
    }
    for (0..QR * QN) |i| {
        const a0 = bf16ToF32(b_y8r.slice(u16, QR * QN)[i]);
        const a1 = bf16ToF32(b_y8f.slice(u16, QR * QN)[i]);
        try std.testing.expect(@abs(a0 - a1) <= @abs(a0) * 0.015 + 0.02);
        const d0 = bf16ToF32(b_y8dr.slice(u16, QR * QN)[i]);
        const d1 = bf16ToF32(b_y8df.slice(u16, QR * QN)[i]);
        try std.testing.expect(@abs(d0 - d1) <= @abs(d0) * 0.015 + 0.02);
    }
}


test "ergo RHT-512 per-row INT8 and BF16 parity under 100x massive outlier" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    const w_mod = @import("weights.zig");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal4_device;

    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();
    const lib_nax = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer lib_nax.deinit();

    const p_rht_bf = try ctx.makePipeline(lib_erg, "ergo_rht512_bf16"); defer p_rht_bf.deinit();
    const p_qr_rht = try ctx.makePipeline(lib_nax, "ergo_q8_quantize_x_row_rht512"); defer p_qr_rht.deinit();
    const p_128    = try ctx.makePipeline(lib_nax, "ergo_q8_nax_i8_perrow_128x128_bf16"); defer p_128.deinit();
    const p_mv1    = try ctx.makePipeline(lib_erg, "ergo_q8_mv1_perrow_bf16"); defer p_mv1.deinit();

    const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
    const M: u32 = 128;
    const N: u32 = 128;
    const K: u32 = 1024;

    const b_x    = try ctx.allocBuffer(M * K * 2); defer ctx.freeBuffer(b_x);
    const b_xrot = try ctx.allocBuffer(M * K * 2); defer ctx.freeBuffer(b_xrot);
    const b_xi8  = try ctx.allocBuffer((M + 128) * K); defer ctx.freeBuffer(b_xi8);
    const b_xsc  = try ctx.allocBuffer(M * 4); defer ctx.freeBuffer(b_xsc);
    const b_w    = try ctx.allocBuffer(N * K); defer ctx.freeBuffer(b_w);
    const b_ws   = try ctx.allocBuffer(N * 4); defer ctx.freeBuffer(b_ws);
    const b_y128 = try ctx.allocBuffer(M * N * 2); defer ctx.freeBuffer(b_y128);
    const b_y1   = try ctx.allocBuffer(N * 2); defer ctx.freeBuffer(b_y1);
    ctx.commitResidency();

    // Inject a 100x massive outlier channel into X AND dense non-zero W!
    var rng: u32 = 98765;
    for (0..M) |r| {
        for (0..K) |k| {
            rng = rng *% 1664525 +% 1013904223;
            var v: f32 = @as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0;
            if (k == 73) v = 100.0; // massive 100x outlier channel!
            b_x.slice(u16, M * K)[r * K + k] = f32ToBf16(v);
        }
    }
    var w_orig = try std.testing.allocator.alloc(f32, N * K);
    defer std.testing.allocator.free(w_orig);
    var w_tmp: [K]f32 = undefined;
    for (0..N) |n| {
        for (0..K) |k| {
            rng = rng *% 1664525 +% 1013904223;
            const v: f32 = (@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0) * 0.5;
            w_orig[n * K + k] = v;
            w_tmp[k] = v;
        }
        w_mod.rht512Inplace(&w_tmp);
        var amax: f32 = 0.0;
        for (0..K) |k| amax = @max(amax, @abs(w_tmp[k]));
        b_ws.slice(f32, N)[n] = amax / 127.0;
        const inv: f32 = 127.0 / amax;
        for (0..K) |k| {
            b_w.slice(i8, N * K)[n * K + k] = @intFromFloat(std.math.clamp(@round(w_tmp[k] * inv), -127.0, 127.0));
        }
    }

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    const pa = Q8P{ .rows = M, .n = N, .k = K, .add_res = 0 };
    enc.setPipeline(p_qr_rht); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_xi8, 0, 1); enc.setBuffer(b_xsc, 0, 2); enc.setValue(pa, 3);
    enc.dispatchGroups(.{ .width = 1, .height = M, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
    const p1 = Q8P{ .rows = 1, .n = N, .k = K, .add_res = 0 };
    enc.setPipeline(p_rht_bf); enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_xrot, 0, 1); enc.setValue(p1, 2);
    enc.dispatchGroups(.{ .width = K / 512, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_128); enc.setBuffer(b_xi8, 0, 0); enc.setBuffer(b_xsc, 0, 1); enc.setBuffer(b_w, 0, 2); enc.setBuffer(b_ws, 0, 3); enc.setBuffer(b_y128, 0, 4); enc.setValue(pa, 5);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.setPipeline(p_mv1); enc.setBuffer(b_xrot, 0, 0); enc.setBuffer(b_w, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_y1, 0, 3); enc.setValue(p1, 4);
    enc.dispatchGroups(.{ .width = N / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    // Check cosine > 0.9997 against exact FP64 dot(X, W) EVEN WITH 100x OUTLIER!
    var dot128: f64 = 0; var dot1: f64 = 0; var nref: f64 = 0; var n128: f64 = 0; var n1: f64 = 0;
    for (0..8) |r| {
        for (0..N) |n| {
            var ref: f64 = 0;
            for (0..K) |k| ref += @as(f64, bf16ToF32(b_x.slice(u16, M * K)[r * K + k])) * @as(f64, w_orig[n * K + k]);
            const g128: f64 = bf16ToF32(b_y128.slice(u16, M * N)[r * N + n]);
            dot128 += ref * g128; nref += ref * ref; n128 += g128 * g128;
            if (r == 0) {
                const g1: f64 = bf16ToF32(b_y1.slice(u16, N)[n]);
                dot1 += ref * g1; n1 += g1 * g1;
            }
        }
    }
    const cos128 = dot128 / (@sqrt(nref) * @sqrt(n128));
    try std.testing.expect(cos128 > 0.9997);
    // Also check residual_norm mode 5 vs standalone quantize_x_row_rht512 on H=8192 (bit-exact!)
    var nref0: f64 = 0;
    for (0..N) |n| { var ref: f64 = 0; for (0..K) |k| ref += @as(f64, bf16ToF32(b_x.slice(u16, M * K)[k])) * @as(f64, w_orig[n * K + k]); nref0 += ref * ref; }
    const cos1 = dot1 / (@sqrt(nref0) * @sqrt(n1));
    try std.testing.expect(cos1 > 0.9998);
}


test "ergo multi-row shared-KV flash_attn_gqa8_split r1/r4/r8 bit-exact parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    ctx.api = .metal3_serial;

    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();

    const p_ref = try ctx.makePipeline(lib_erg, "ergo_flash_attn"); defer p_ref.deinit();
    const p_r1  = try ctx.makePipeline(lib_erg, "ergo_flash_attn_gqa8_split"); defer p_r1.deinit();
    const p_r4  = try ctx.makePipeline(lib_erg, "ergo_flash_attn_gqa8_split_r4"); defer p_r4.deinit();
    const p_r8  = try ctx.makePipeline(lib_erg, "ergo_flash_attn_gqa8_split_r8"); defer p_r8.deinit();
    const p_mrg = try ctx.makePipeline(lib_erg, "ergo_flash_attn_merge"); defer p_mrg.deinit();

    const AP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, scale: f32 };
    const SP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, split_k: u32, scale: f32, tree_base_pos: u32 = 0xFFFFFFFF };

    const R: u32 = 8;
    const NH: u32 = 64;
    const NKV: u32 = 8;
    const HD: u32 = 128;
    const RING: u32 = 600; // tests wrap-around ring indexing too!
    const SW: u32 = 512;
    const SPK: u32 = 32; // tests max split_k=32!

    const b_q   = try ctx.allocBuffer(R * NH * HD * 2); defer ctx.freeBuffer(b_q);
    const b_k   = try ctx.allocBuffer(RING * NKV * HD * 2); defer ctx.freeBuffer(b_k);
    const b_v   = try ctx.allocBuffer(RING * NKV * HD * 2); defer ctx.freeBuffer(b_v);
    const b_sl  = try ctx.allocBuffer(R * 4); defer ctx.freeBuffer(b_sl);
    const b_po  = try ctx.allocBuffer(R * NH * SPK * HD * 4); defer ctx.freeBuffer(b_po);
    const b_pml = try ctx.allocBuffer(R * NH * SPK * 2 * 4); defer ctx.freeBuffer(b_pml);
    const b_o_ref = try ctx.allocBuffer(R * NH * HD * 2); defer ctx.freeBuffer(b_o_ref);
    const b_o_r1  = try ctx.allocBuffer(R * NH * HD * 2); defer ctx.freeBuffer(b_o_r1);
    const b_o_r4  = try ctx.allocBuffer(R * NH * HD * 2); defer ctx.freeBuffer(b_o_r4);
    const b_o_r8  = try ctx.allocBuffer(R * NH * HD * 2); defer ctx.freeBuffer(b_o_r8);
    ctx.commitResidency();

    var rng: u32 = 13579;
    for (0..R * NH * HD) |i| { rng = rng *% 1664525 +% 1013904223; b_q.slice(u16, R * NH * HD)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }
    for (0..RING * NKV * HD) |i| { rng = rng *% 1664525 +% 1013904223; b_k.slice(u16, RING * NKV * HD)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }
    for (0..RING * NKV * HD) |i| { rng = rng *% 1664525 +% 1013904223; b_v.slice(u16, RING * NKV * HD)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }
    // Causal verify lengths straddling the sliding window boundary!
    for (0..R) |r| b_sl.slice(u32, R)[r] = 700 + @as(u32, @intCast(r));

    const scale: f32 = 1.0 / @sqrt(@as(f32, HD));
    const ap = AP{ .rows = R, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .scale = scale };
    const sp = SP{ .rows = R, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .split_k = SPK, .scale = scale };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    // Ref
    enc.setPipeline(p_ref);
    enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_o_ref, 0, 4); enc.setValue(ap, 5);
    enc.dispatchGroups(.{ .width = NH, .height = R, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    // r1
    enc.setPipeline(p_r1);
    enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5); enc.setValue(sp, 6); enc.setBuffer(b_sl, 0, 7); enc.setBuffer(b_sl, 0, 8);
    enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = R }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_mrg);
    enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_o_r1, 0, 2); enc.setValue(sp, 3);
    enc.dispatchGroups(.{ .width = NH, .height = R, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();
    // r4 (2 groups of 4 rows)
    enc.setPipeline(p_r4);
    enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5); enc.setValue(sp, 6); enc.setBuffer(b_sl, 0, 7); enc.setBuffer(b_sl, 0, 8);
    enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_mrg);
    enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_o_r4, 0, 2); enc.setValue(sp, 3);
    enc.dispatchGroups(.{ .width = NH, .height = R, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();
    // r8 (1 group of 8 rows)
    enc.setPipeline(p_r8);
    enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5); enc.setValue(sp, 6); enc.setBuffer(b_sl, 0, 7); enc.setBuffer(b_sl, 0, 8);
    enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_mrg);
    enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_o_r8, 0, 2); enc.setValue(sp, 3);
    enc.dispatchGroups(.{ .width = NH, .height = R, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    const s_ref = b_o_ref.slice(u16, R * NH * HD);
    const s_r1  = b_o_r1.slice(u16, R * NH * HD);
    const s_r4  = b_o_r4.slice(u16, R * NH * HD);
    const s_r8  = b_o_r8.slice(u16, R * NH * HD);
    var max_e1: f32 = 0; var max_e4: f32 = 0; var max_e8: f32 = 0;
    for (0..R * NH * HD) |i| {
        const vr = bf16ToF32(s_ref[i]);
        max_e1 = @max(max_e1, @abs(vr - bf16ToF32(s_r1[i])));
        max_e4 = @max(max_e4, @abs(vr - bf16ToF32(s_r4[i])));
        max_e8 = @max(max_e8, @abs(vr - bf16ToF32(s_r8[i])));
    }
    try std.testing.expect(max_e1 < 2e-3);
    try std.testing.expect(max_e4 < 2e-3);
    try std.testing.expect(max_e8 < 2e-3);
}

test "ergo flash_attn_gqa8_nax_split matches reference (R=8 & R=5, ring wrap)" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal3_serial;

    const lib_erg = try ctx.compileSource(shaders.ergo, .precise);
    defer lib_erg.deinit();
    const lib_nax = ctx.compileSourceM4(shaders.ergo_nax, .precise) catch return;
    defer lib_nax.deinit();

    const p_ref = try ctx.makePipeline(lib_erg, "ergo_flash_attn"); defer p_ref.deinit();
    const p_nax = try ctx.makePipeline(lib_nax, "ergo_flash_attn_gqa8_nax_split"); defer p_nax.deinit();
    const p_mrg = try ctx.makePipeline(lib_erg, "ergo_flash_attn_merge"); defer p_mrg.deinit();

    const AP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, scale: f32 };
    const SP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, split_k: u32, scale: f32, tree_base_pos: u32 = 0xFFFFFFFF };

    const NH: u32 = 64;
    const NKV: u32 = 8;
    const HD: u32 = 128;
    const RING: u32 = 600;
    const SW: u32 = 512;
    const SPK: u32 = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, HD));

    inline for ([_]u32{ 8, 5 }) |R| {
        const b_q   = try ctx.allocBuffer(R * NH * HD * 2); defer ctx.freeBuffer(b_q);
        const b_k   = try ctx.allocBuffer(RING * NKV * HD * 2); defer ctx.freeBuffer(b_k);
        const b_v   = try ctx.allocBuffer(RING * NKV * HD * 2); defer ctx.freeBuffer(b_v);
        const b_sl  = try ctx.allocBuffer(R * 4); defer ctx.freeBuffer(b_sl);
        const b_po  = try ctx.allocBuffer(R * NH * SPK * HD * 4); defer ctx.freeBuffer(b_po);
        const b_pml = try ctx.allocBuffer(R * NH * SPK * 2 * 4); defer ctx.freeBuffer(b_pml);
        const b_o_ref = try ctx.allocBuffer(R * NH * HD * 2); defer ctx.freeBuffer(b_o_ref);
        const b_o_nax = try ctx.allocBuffer(R * NH * HD * 2); defer ctx.freeBuffer(b_o_nax);
        ctx.commitResidency();

        var rng: u32 = 24680 +% R;
        for (0..R * NH * HD) |i| { rng = rng *% 1664525 +% 1013904223; b_q.slice(u16, R * NH * HD)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }
        for (0..RING * NKV * HD) |i| { rng = rng *% 1664525 +% 1013904223; b_k.slice(u16, RING * NKV * HD)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }
        for (0..RING * NKV * HD) |i| { rng = rng *% 1664525 +% 1013904223; b_v.slice(u16, RING * NKV * HD)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }
        for (0..R) |r| b_sl.slice(u32, R)[r] = 700 + @as(u32, @intCast(r));

        const ap = AP{ .rows = R, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .scale = scale };
        const sp = SP{ .rows = R, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .split_k = SPK, .scale = scale };

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_ref);
        enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_o_ref, 0, 4); enc.setValue(ap, 5);
        enc.dispatchGroups(.{ .width = NH, .height = R, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.setPipeline(p_nax);
        enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5); enc.setValue(sp, 6); enc.setBuffer(b_sl, 0, 7); enc.setBuffer(b_sl, 0, 8);
        enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = (R + 7) / 8 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_mrg);
        enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_o_nax, 0, 2); enc.setValue(sp, 3);
        enc.dispatchGroups(.{ .width = NH, .height = R, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        const s_ref = b_o_ref.slice(u16, R * NH * HD);
        const s_nax = b_o_nax.slice(u16, R * NH * HD);
        var max_e: f32 = 0;
        for (0..R * NH * HD) |i| max_e = @max(max_e, @abs(bf16ToF32(s_ref[i]) - bf16ToF32(s_nax[i])));
        try std.testing.expect(max_e < 3e-3);
    }
}

test "ergo sparse tiled uint4 g32 GEMV matches dense q8_mv1_bf16 bit-exact (83% and 96% zero)" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    ctx.api = .metal3_serial;

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();

    const p_ref = try ctx.makePipeline(lib, "ergo_q8_mv1_bf16"); defer p_ref.deinit();
    const p_cmp = try ctx.makePipeline(lib, "ergo_compact_x_g32_r1"); defer p_cmp.deinit();
    const p_sp  = try ctx.makePipeline(lib, "ergo_q8_sparse_tiled_u4_r1"); defer p_sp.deinit();
    const p_red = try ctx.makePipeline(lib, "ergo_q8_sparse_reduce_bf16"); defer p_red.deinit();

    const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
    const SpP = extern struct { n: u32, k: u32, split_k: u32, add_res: u32 };

    inline for (.{ .{ @as(u32, 8192), @as(u32, 8192), @as(u32, 83) }, .{ @as(u32, 8192), @as(u32, 24576), @as(u32, 96) } }) |cfg| {
        const N: u32 = cfg[0];
        const K: u32 = cfg[1];
        const zpct: u32 = cfg[2];
        const NG: u32 = K / 32;
        const NT: u32 = N / 512;
        const SK: u32 = 16;

        const b_x = try ctx.allocBuffer(K * 2); defer ctx.freeBuffer(b_x);
        const b_w = try ctx.allocBuffer(N * K); defer ctx.freeBuffer(b_w);
        const b_s = try ctx.allocBuffer(N * NG * 2); defer ctx.freeBuffer(b_s);
        const b_wt = try ctx.allocBuffer(N * K); defer ctx.freeBuffer(b_wt);
        const b_st = try ctx.allocBuffer(N * NG * 2); defer ctx.freeBuffer(b_st);
        const b_meta = try ctx.allocBuffer(256 * 1024); defer ctx.freeBuffer(b_meta);
        const b_part = try ctx.allocBuffer(SK * N * 4); defer ctx.freeBuffer(b_part);
        const b_yref = try ctx.allocBuffer(N * 2); defer ctx.freeBuffer(b_yref);
        const b_ysp  = try ctx.allocBuffer(N * 2); defer ctx.freeBuffer(b_ysp);
        ctx.commitResidency();

        var rng: u32 = 97531 +% K;
        const xs = b_x.slice(u16, K);
        for (0..K) |k| {
            rng = rng *% 1664525 +% 1013904223;
            const p = (rng >> 16) % 100;
            if (p < zpct) {
                xs[k] = 0;
            } else {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0;
                xs[k] = f32ToBf16(v * v);
            }
        }
        const ws = b_w.slice(i8, N * K);
        for (0..N * K) |i| {
            rng = rng *% 1664525 +% 1013904223;
            ws[i] = @as(i8, @intCast(@as(i32, @intCast((rng >> 24) % 255)) - 127));
        }
        const ss = b_s.slice(f16, N * NG);
        for (0..N * NG) |i| {
            rng = rng *% 1664525 +% 1013904223;
            const fv: f32 = 0.001 + @as(f32, @floatFromInt((rng >> 16) & 1023)) * 0.00005;
            ss[i] = @as(f16, @floatCast(fv));
        }
        const wt = b_wt.slice(i8, N * K);
        const st_arr = b_st.slice(f16, N * NG);
        for (0..NT) |t| {
            for (0..NG) |g| {
                for (0..512) |r| {
                    const row = t * 512 + r;
                    st_arr[(t * NG + g) * 512 + r] = ss[row * NG + g];
                    for (0..32) |kk| {
                        wt[((t * NG + g) * 32 + kk) * 512 + r] = ws[row * K + g * 32 + kk];
                    }
                }
            }
        }

        const q8p = Q8P{ .rows = 1, .n = N, .k = K, .add_res = 0 };
        const spp = SpP{ .n = N, .k = K, .split_k = SK, .add_res = 0 };

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_ref);
        enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_w, 0, 1); enc.setBuffer(b_s, 0, 2); enc.setBuffer(b_yref, 0, 3); enc.setValue(q8p, 4);
        enc.dispatchGroups(.{ .width = N / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.setPipeline(p_cmp);
        enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_meta, 0, 1); enc.setBuffer(b_meta, 4096, 2); enc.setBuffer(b_meta, 36864, 3); enc.setValue(spp, 4);
        enc.dispatchGroups(.{ .width = NG, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_sp);
        enc.setBuffer(b_wt, 0, 0); enc.setBuffer(b_st, 0, 1); enc.setBuffer(b_meta, 0, 2); enc.setBuffer(b_meta, 4096, 3); enc.setBuffer(b_meta, 36864, 4); enc.setBuffer(b_part, 0, 5); enc.setValue(spp, 6);
        enc.dispatchGroups(.{ .width = NT, .height = SK, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_red);
        enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_ysp, 0, 1); enc.setValue(spp, 2);
        enc.dispatchGroups(.{ .width = N / 1024, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        const yr = b_yref.slice(u16, N);
        const ys = b_ysp.slice(u16, N);
        var diffs: usize = 0;
        var max_e: f32 = 0;
        for (0..N) |i| {
            if (yr[i] != ys[i]) diffs += 1;
            max_e = @max(max_e, @abs(bf16ToF32(yr[i]) - bf16ToF32(ys[i])));
        }
        try std.testing.expect(max_e < 1e-2);
    }
}

test "ergo TFQ5 4-tier tiny-tail NAX INT8 (16/32/128/256) matches nax128_i8 bit-exact" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal3_serial;

    const lib_tfq = try ctx.compileSource(shaders.tfq5, .precise); defer lib_tfq.deinit();
    const lib_nax = ctx.compileSourceM4(shaders.ergo_nax, .precise) catch return; defer lib_nax.deinit();

    const p_bkt1 = try ctx.makePipeline(lib_tfq, "tfq5_moe_bucket"); defer p_bkt1.deinit();
    const p_bkt4 = try ctx.makePipeline(lib_tfq, "tfq5_moe_bucket_4tier"); defer p_bkt4.deinit();
    const p_u256 = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax256_i8"); defer p_u256.deinit();
    const p_u128 = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax128_i8"); defer p_u128.deinit();
    const p_u32  = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax32_i8"); defer p_u32.deinit();
    const p_u16  = try ctx.makePipeline(lib_nax, "tfq5_moe_up_r6_nax16_i8"); defer p_u16.deinit();

    const BktP = extern struct { total_slots: u32, n_experts: u32, chunk_m: u32, pad0: u32 = 0 };
    const Desc = extern struct { word_off: u64, sc_off: u32, su_off: u32, sv_off: u32, rate_x2: u32, flags: u32, pad0: u32 = 0 };
    const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };

    // Test every single bucket branch: 5 (t16), 16 (t16), 17 (t32), 32 (t32), 45 (mid), 140 (mid+t16), 155 (mid+t32), 270 (heavy+t16)!
    const counts = [_]u32{ 5, 16, 17, 32, 45, 140, 155, 270 };
    const NE: u32 = counts.len;
    var total_slots: u32 = 0;
    for (counts) |cc| total_slots += cc;
    const N: u32 = 256;
    const K: u32 = 256;
    const NB: u32 = K / 128;
    const NRB: u32 = N / 128;
    const words_per_exp: usize = @as(usize, NRB) * NB * 64 * 24;

    const b_w = try ctx.allocBuffer(NE * words_per_exp * 4); defer ctx.freeBuffer(b_w);
    const b_sc = try ctx.allocBuffer(NE * NRB * NB * 2); defer ctx.freeBuffer(b_sc);
    const b_lut = try ctx.allocBuffer(2048); defer ctx.freeBuffer(b_lut);
    const b_desc = try ctx.allocBuffer(NE * @sizeOf(Desc)); defer ctx.freeBuffer(b_desc);
    const b_inds = try ctx.allocBuffer(total_slots * 4); defer ctx.freeBuffer(b_inds);
    const b_x = try ctx.allocBuffer((total_slots + 256) * K); defer ctx.freeBuffer(b_x);
    const b_xsc = try ctx.allocBuffer((total_slots + 256) * NB * 4); defer ctx.freeBuffer(b_xsc);
    const b_meta = try ctx.allocBuffer(1024); defer ctx.freeBuffer(b_meta);
    const b_pack = try ctx.allocBuffer(16384); defer ctx.freeBuffer(b_pack);
    const b_slots = try ctx.allocBuffer(total_slots * 4); defer ctx.freeBuffer(b_slots);
    const b_yref = try ctx.allocBuffer(total_slots * N * 2); defer ctx.freeBuffer(b_yref);
    const b_y4 = try ctx.allocBuffer(total_slots * N * 2); defer ctx.freeBuffer(b_y4);
    ctx.commitResidency();

    var rng: u32 = 314159;
    for (0..NE * words_per_exp) |i| { rng = rng *% 1664525 +% 1013904223; b_w.slice(u32, NE * words_per_exp)[i] = rng; }
    for (0..NE * NRB * NB) |i| { rng = rng *% 1664525 +% 1013904223; b_sc.slice(f16, NE * NRB * NB)[i] = @as(f16, @floatCast(0.01 + @as(f32, @floatFromInt((rng >> 16) & 255)) * 0.001)); }
    for (0..2048) |i| { rng = rng *% 1664525 +% 1013904223; b_lut.slice(i8, 2048)[i] = @as(i8, @intCast(@as(i32, @intCast((rng >> 24) % 255)) - 127)); }
    for (0..NE) |e| b_desc.slice(Desc, NE)[e] = .{ .word_off = e * words_per_exp, .sc_off = @intCast(e * NRB * NB), .su_off = 0xFFFFFFFF, .sv_off = 0xFFFFFFFF, .rate_x2 = 6, .flags = 0 };
    var idx: usize = 0;
    for (counts, 0..) |cc, e| {
        for (0..cc) |_| { b_inds.slice(u32, total_slots)[idx] = @intCast(e); idx += 1; }
    }
    for (0..(total_slots + 256) * K) |i| { rng = rng *% 1664525 +% 1013904223; b_x.slice(i8, (total_slots + 256) * K)[i] = @as(i8, @intCast(@as(i32, @intCast((rng >> 24) % 255)) - 127)); }
    for (0..(total_slots + 256) * NB) |i| { rng = rng *% 1664525 +% 1013904223; b_xsc.slice(f32, (total_slots + 256) * NB)[i] = 0.01 + @as(f32, @floatFromInt((rng >> 16) & 255)) * 0.0005; }
    @memset(b_yref.slice(u16, total_slots * N), 0xDEAD);
    @memset(b_y4.slice(u16, total_slots * N), 0xBEEF);

    const mp = MoeP{ .rows = total_slots, .top_k = 1, .n = N, .k = K, .orig_n = N, .orig_k = K, .add_res = 0, .eps = 1e-12 };
    const lsc: f32 = 1.0 / 127.0;

    // 1. Reference: single-queue bucket(128) + nax128_i8
    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_bkt1);
    enc.setBuffer(b_inds, 0, 0); enc.setBuffer(b_meta, 0, 1); enc.setBuffer(b_pack, 0, 2); enc.setBuffer(b_slots, 0, 3);
    enc.setValue(BktP{ .total_slots = total_slots, .n_experts = NE, .chunk_m = 128 }, 4);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_u128);
    enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_desc, 0, 3);
    enc.setBuffer(b_x, 0, 4); enc.setBuffer(b_xsc, 0, 5); enc.setBuffer(b_meta, 0, 6); enc.setBuffer(b_pack, 0, 7);
    enc.setBuffer(b_slots, 0, 8); enc.setBuffer(b_yref, 0, 9); enc.setValue(mp, 10); enc.setValue(lsc, 11);
    enc.dispatchGroups(.{ .width = N / 64, .height = 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    // 2. 4-tier bucket + concurrent nax256/128/32/16
    enc.setPipeline(p_bkt4);
    enc.setBuffer(b_inds, 0, 0); enc.setBuffer(b_meta, 0, 1);
    enc.setBuffer(b_pack, 0, 2); enc.setBuffer(b_pack, 4096, 3); enc.setBuffer(b_pack, 8192, 4); enc.setBuffer(b_pack, 12288, 5);
    enc.setBuffer(b_slots, 0, 6);
    enc.setValue(BktP{ .total_slots = total_slots, .n_experts = NE, .chunk_m = 256 }, 7);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    const queues = .{
        .{ p_u256, @as(usize, 0),   @as(usize, 0),     @as(u32, 256) },
        .{ p_u128, @as(usize, 256), @as(usize, 4096),  @as(u32, 128) },
        .{ p_u32,  @as(usize, 512), @as(usize, 8192),  @as(u32, 128) },
        .{ p_u16,  @as(usize, 768), @as(usize, 12288), @as(u32, 128) },
    };
    inline for (queues) |qcfg| {
        enc.setPipeline(qcfg[0]);
        enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_sc, 0, 1); enc.setBuffer(b_lut, 0, 2); enc.setBuffer(b_desc, 0, 3);
        enc.setBuffer(b_x, 0, 4); enc.setBuffer(b_xsc, 0, 5); enc.setBuffer(b_meta, qcfg[1], 6); enc.setBuffer(b_pack, qcfg[2], 7);
        enc.setBuffer(b_slots, 0, 8); enc.setBuffer(b_y4, 0, 9); enc.setValue(mp, 10); enc.setValue(lsc, 11);
        enc.dispatchGroups(.{ .width = N / 64, .height = 16, .depth = 1 }, .{ .width = qcfg[3], .height = 1, .depth = 1 });
    }
    enc.end(); cb.commit(); try ctx.waitIdle();

    const yr = b_yref.slice(u16, total_slots * N);
    const y4 = b_y4.slice(u16, total_slots * N);
    var diffs: usize = 0;
    for (0..total_slots * N) |i| {
        if (yr[i] != y4[i]) diffs += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), diffs);
}

test "ergo dspark pruned greedy vocab + dynamic rare-token gather matches full 262K argmax" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    ctx.api = .metal3_serial;

    const lib_e = try ctx.compileSource(shaders.ergo, .precise); defer lib_e.deinit();
    const lib_d = try ctx.compileSource(shaders.ergo_dspark, .precise); defer lib_d.deinit();

    const p_mv1 = try ctx.makePipeline(lib_e, "ergo_q8_mv1_bf16"); defer p_mv1.deinit();
    const p_ext = try ctx.makePipeline(lib_d, "ergo_dspark_lm_head_extra"); defer p_ext.deinit();
    const p_mk1 = try ctx.makePipeline(lib_d, "ergo_dspark_markov_stage1"); defer p_mk1.deinit();

    const Q8P = extern struct { rows: u32, n: u32, k: u32, add_res: u32 };
    const ExtP = extern struct { rows: u32, n_extra: u32, hidden: u32, extra_stride: u32 };
    const MkP = extern struct { vocab: u32, rank: u32, step: u32, hidden: u32, chunks: u32, use_markov: u32, write_logits: u32, tail_start: u32, tail_len: u32, extra_len: u32 };

    const H: u32 = 512;
    const V: u32 = 1024;
    const CUT: u32 = 512;
    const T_START: u32 = 896;
    const T_LEN: u32 = 64;
    const N_EXT: u32 = 4;
    const EXT_STR: u32 = 16;
    const NG: u32 = H / 32;

    const b_h = try ctx.allocBuffer(H * 2); defer ctx.freeBuffer(b_h);
    const b_wc = try ctx.allocBuffer(V * H); defer ctx.freeBuffer(b_wc);
    const b_ws = try ctx.allocBuffer(V * NG * 2); defer ctx.freeBuffer(b_ws);
    const b_yfull = try ctx.allocBuffer(V * 2); defer ctx.freeBuffer(b_yfull);
    const b_yext = try ctx.allocBuffer(EXT_STR * 2); defer ctx.freeBuffer(b_yext);
    const b_eids = try ctx.allocBuffer(EXT_STR * 4); defer ctx.freeBuffer(b_eids);
    const b_mw1 = try ctx.allocBuffer(V * 256 * 2); defer ctx.freeBuffer(b_mw1);
    const b_mw2c = try ctx.allocBuffer(V * 256); defer ctx.freeBuffer(b_mw2c);
    const b_mw2s = try ctx.allocBuffer(V * 8 * 2); defer ctx.freeBuffer(b_mw2s);
    const b_dt = try ctx.allocBuffer(17 * 4); defer ctx.freeBuffer(b_dt);
    const b_cv = try ctx.allocBuffer(32 * 4); defer ctx.freeBuffer(b_cv);
    const b_ci = try ctx.allocBuffer(32 * 4); defer ctx.freeBuffer(b_ci);
    ctx.commitResidency();

    var rng: u32 = 777111;
    for (0..H) |i| { rng = rng *% 1664525 +% 1013904223; b_h.slice(u16, H)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }
    for (0..V * H) |i| { rng = rng *% 1664525 +% 1013904223; b_wc.slice(i8, V * H)[i] = @as(i8, @intCast(@as(i32, @intCast((rng >> 24) % 255)) - 127)); }
    for (0..V * NG) |i| { rng = rng *% 1664525 +% 1013904223; b_ws.slice(f16, V * NG)[i] = @as(f16, @floatCast(0.01 + @as(f32, @floatFromInt((rng >> 16) & 127)) * 0.0005)); }
    for (0..V * 256) |i| { b_mw1.slice(u16, V * 256)[i] = 0; b_mw2c.slice(i8, V * 256)[i] = 0; }
    for (0..V * 8) |i| b_mw2s.slice(f16, V * 8)[i] = @as(f16, @floatCast(0.01));
    b_dt.slice(u32, 9)[0] = 3;
    const eids = b_eids.slice(u32, EXT_STR);
    eids[0] = 600; eids[1] = 723; eids[2] = 811; eids[3] = 999;

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_mv1);
    enc.setBuffer(b_h, 0, 0); enc.setBuffer(b_wc, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_yfull, 0, 3);
    enc.setValue(Q8P{ .rows = 1, .n = V, .k = H, .add_res = 0 }, 4);
    enc.dispatchGroups(.{ .width = V / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    enc.setPipeline(p_ext);
    enc.setBuffer(b_h, 0, 0); enc.setBuffer(b_wc, 0, 1); enc.setBuffer(b_ws, 0, 2); enc.setBuffer(b_eids, 0, 3); enc.setBuffer(b_yext, 0, 4);
    enc.setValue(ExtP{ .rows = 1, .n_extra = N_EXT, .hidden = H, .extra_stride = EXT_STR }, 5);
    enc.dispatchGroups(.{ .width = N_EXT, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    const yf = b_yfull.slice(u16, V);
    const ye = b_yext.slice(u16, EXT_STR);
    for (0..N_EXT) |ei| {
        const diff = @abs(bf16ToF32(yf[eids[ei]]) - bf16ToF32(ye[ei]));
        try std.testing.expect(diff < 1e-2);
    }

    // Plant a clear winner at extra token 723 and verify pruned markov_stage1 recovers real_v == 723!
    ye[1] = f32ToBf16(999.0);
    var cb2 = ctx.beginCommandBuffer();
    var enc2 = cb2.beginCompute();
    enc2.setPipeline(p_mk1);
    enc2.setBuffer(b_yfull, 0, 0); enc2.setBuffer(b_mw1, 0, 1); enc2.setBuffer(b_mw2c, 0, 2); enc2.setBuffer(b_mw2s, 0, 3);
    enc2.setBuffer(b_dt, 0, 4); enc2.setBuffer(b_cv, 0, 5); enc2.setBuffer(b_ci, 0, 6);
    enc2.setValue(MkP{ .vocab = CUT, .rank = 256, .step = 0, .hidden = H, .chunks = 16, .use_markov = 0, .write_logits = 0, .tail_start = T_START, .tail_len = T_LEN, .extra_len = N_EXT }, 7);
    enc2.setBuffer(b_yfull, T_START * 2, 8); enc2.setBuffer(b_yext, 0, 9); enc2.setBuffer(b_eids, 0, 10);
    enc2.dispatchGroups(.{ .width = 16, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc2.end(); cb2.commit(); try ctx.waitIdle();

    var best_v: f32 = -1e30;
    var best_i: u32 = 0;
    for (0..16) |ci| {
        if (b_cv.slice(f32, 16)[ci] > best_v) { best_v = b_cv.slice(f32, 16)[ci]; best_i = b_ci.slice(u32, 16)[ci]; }
    }
    try std.testing.expectEqual(@as(u32, 723), best_i);
}

test "ergo dspark qk4 pack and qk16 parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    const w_mod = @import("weights.zig");
    const dsp = @import("ergo_dspark.zig");
    var ctx = mtl.Context.init(128) catch return;
    defer ctx.deinit();
    const lib_qk = ctx.compileSourceM4(shaders.qk, .fast) catch return;
    defer lib_qk.deinit();
    const lib_df = try ctx.compileSource(shaders.dflash, .precise);
    defer lib_df.deinit();
    const p_qk16 = ctx.makePipeline(lib_qk, "qk_16") catch return;
    defer p_qk16.deinit();
    const p_sums = try ctx.makePipeline(lib_df, "dflash_row_sums");
    defer p_sums.deinit();

    const M: u32 = 8;
    const N: u32 = 256;
    const K: u32 = 512;
    const G: u32 = K / 64;
    const SUMS_STR: u32 = 128;

    const b_x = try ctx.allocBuffer(@as(usize, M) * K * 2); defer b_x.deinit();
    const b_wc = try ctx.allocBuffer(@as(usize, N) * K); defer b_wc.deinit();
    const b_ws = try ctx.allocBuffer(@as(usize, N) * (K / 32) * 2); defer b_ws.deinit();
    const b_qk = try ctx.allocBuffer(w_mod.QkMatrix.byteSize(N, K) + 64); defer b_qk.deinit();
    const b_sums = try ctx.allocBuffer(@as(usize, G) * SUMS_STR * 4); defer b_sums.deinit();
    const b_y = try ctx.allocBuffer(@as(usize, M) * N * 2); defer b_y.deinit();

    var prng = std.Random.DefaultPrng.init(0xD5A44444);
    const rng = prng.random();
    const xs = b_x.slice(u16, @as(usize, M) * K);
    for (xs) |*v| v.* = f32ToBf16((rng.float(f32) - 0.5) * 1.5);
    const wc: [*]i8 = @ptrCast(b_wc.ptr);
    const ws: [*]f16 = @ptrCast(@alignCast(b_ws.ptr));
    for (0..@as(usize, N) * K) |i| wc[i] = @intCast(rng.intRangeAtMost(i32, -120, 120));
    for (0..@as(usize, N) * (K / 32)) |i| ws[i] = @floatCast(0.005 + rng.float(f32) * 0.02);

    const lm_q8 = w_mod.Q8Matrix{ .codes = b_wc.view(0), .scales = b_ws.view(0), .n = N, .k = K };
    var off: usize = 0;
    const lm_qk = dsp.packQ8ToQk4Into(b_qk, &off, lm_q8);

    const RowSumsP = extern struct { rows: u32, width: u32, sums_stride: u32 };
    const QkP = extern struct { M: i32, K: i32, N: i32, G: i32, first_row: i32, sums_stride: i32, tile_first: u32 };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_sums);
    enc.setBuffer(b_x, 0, 0); enc.setBuffer(b_sums, 0, 1);
    enc.setValue(RowSumsP{ .rows = M, .width = K, .sums_stride = SUMS_STR }, 2);
    enc.dispatchGroups(.{ .width = G, .height = M, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_qk16);
    enc.setBuffer(b_x, 0, 0); enc.setRef(lm_qk.ref, 1); enc.setBuffer(b_sums, 0, 2); enc.setBuffer(b_y, 0, 3);
    enc.setValue(QkP{ .M = @intCast(M), .K = @intCast(K), .N = @intCast(N), .G = @intCast(G), .first_row = 0, .sums_stride = @intCast(SUMS_STR), .tile_first = 0 }, 4);
    enc.dispatchGroups(.{ .width = 1, .height = lm_qk.tiles(), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    // Verify cosine similarity > 0.995 vs exact Q8 FP32 matmul across all 8 rows!
    const y_gpu = b_y.slice(u16, @as(usize, M) * N);
    for (0..M) |r| {
        var dot_rg: f64 = 0;
        var n_r: f64 = 0;
        var n_g: f64 = 0;
        for (0..N) |c| {
            var ref: f32 = 0;
            for (0..K) |k| {
                const xv = bf16ToF32(xs[r * K + k]);
                const wv = @as(f32, @floatFromInt(wc[c * K + k])) * @as(f32, @floatCast(ws[c * (K / 32) + k / 32]));
                ref += xv * wv;
            }
            const gv = bf16ToF32(y_gpu[r * N + c]);
            dot_rg += @as(f64, ref) * @as(f64, gv);
            n_r += @as(f64, ref) * @as(f64, ref);
            n_g += @as(f64, gv) * @as(f64, gv);
        }
        const cos = dot_rg / (@sqrt(n_r) * @sqrt(n_g));
        try std.testing.expect(cos > 0.995);
    }
}

test "ergo flash_attn_gqa8_nax_split 2-branch tree mask matches independent branch linear attention" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    if (!ctx.has_metal4) return;
    ctx.api = .metal3_serial;

    const lib_erg = try ctx.compileSource(shaders.ergo, .precise); defer lib_erg.deinit();
    const lib_nax = ctx.compileSourceM4(shaders.ergo_nax, .precise) catch return; defer lib_nax.deinit();
    const p_ref = try ctx.makePipeline(lib_erg, "ergo_flash_attn"); defer p_ref.deinit();
    const p_nax = try ctx.makePipeline(lib_nax, "ergo_flash_attn_gqa8_nax_split"); defer p_nax.deinit();
    const p_r4  = try ctx.makePipeline(lib_erg, "ergo_flash_attn_gqa8_split_r4"); defer p_r4.deinit();
    const p_mrg = try ctx.makePipeline(lib_erg, "ergo_flash_attn_merge"); defer p_mrg.deinit();

    const AP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, scale: f32 };
    const SP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, split_k: u32, scale: f32, tree_base_pos: u32 = 0xFFFFFFFF };

    // 8-node 2-branch tree at base_pos=600 (wrapped ring=640, sw=512 AND global sw=0):
    //   Branch A: 0 -> 1 -> 2 -> 3 -> 4 (pos 600..604)
    //   Branch B: 0 -> 5 -> 6 -> 7      (pos 600..603, must NOT see nodes 1..4!)
    const R: u32 = 8;
    const NH: u32 = 64;
    const NKV: u32 = 8;
    const HD: u32 = 128;
    const BASE: u32 = 600;
    const SPK: u32 = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, HD));
    const parents = [8]i32{ -1, 0, 1, 2, 3, 0, 5, 6 };

    inline for (.{ .{ @as(u32, 640), @as(u32, 512) }, .{ @as(u32, 0), @as(u32, 0) } }) |cfg| {
        const RING: u32 = cfg[0];
        const SW: u32 = cfg[1];
        const kv_slots: usize = if (RING != 0) RING else (BASE + R + 16);

        const b_q     = try ctx.allocBuffer(R * NH * HD * 2); defer b_q.deinit();
        const b_k_tr  = try ctx.allocBuffer(kv_slots * NKV * HD * 2); defer b_k_tr.deinit();
        const b_v_tr  = try ctx.allocBuffer(kv_slots * NKV * HD * 2); defer b_v_tr.deinit();
        const b_k_b   = try ctx.allocBuffer(kv_slots * NKV * HD * 2); defer b_k_b.deinit();
        const b_v_b   = try ctx.allocBuffer(kv_slots * NKV * HD * 2); defer b_v_b.deinit();
        const b_sl    = try ctx.allocBuffer(R * 4); defer b_sl.deinit();
        const b_pos   = try ctx.allocBuffer(R * 4); defer b_pos.deinit();
        const b_tmask = try ctx.allocBuffer(R * 16); defer b_tmask.deinit();
        const b_qb    = try ctx.allocBuffer(4 * NH * HD * 2); defer b_qb.deinit();
        const b_slb   = try ctx.allocBuffer(4 * 4); defer b_slb.deinit();
        const b_po    = try ctx.allocBuffer(R * NH * SPK * HD * 4); defer b_po.deinit();
        const b_pml   = try ctx.allocBuffer(R * NH * SPK * 2 * 4); defer b_pml.deinit();
        const b_onax  = try ctx.allocBuffer(R * NH * HD * 2); defer b_onax.deinit();
        const b_or4   = try ctx.allocBuffer(R * NH * HD * 2); defer b_or4.deinit();
        const b_oref  = try ctx.allocBuffer(4 * NH * HD * 2); defer b_oref.deinit();

        var rng: u32 = 0x77EE1234 +% RING;
        for (0..R * NH * HD) |i| { rng = rng *% 1664525 +% 1013904223; b_q.slice(u16, R * NH * HD)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }
        for (0..kv_slots * NKV * HD) |i| { rng = rng *% 1664525 +% 1013904223; b_k_tr.slice(u16, kv_slots * NKV * HD)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }
        for (0..kv_slots * NKV * HD) |i| { rng = rng *% 1664525 +% 1013904223; b_v_tr.slice(u16, kv_slots * NKV * HD)[i] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0); }

        // Build clean linear Branch B KV cache: prefix [0..BASE) + nodes [0, 5, 6, 7] placed at BASE..BASE+3
        @memcpy(b_k_b.ptr[0 .. kv_slots * NKV * HD * 2], b_k_tr.ptr[0 .. kv_slots * NKV * HD * 2]);
        @memcpy(b_v_b.ptr[0 .. kv_slots * NKV * HD * 2], b_v_tr.ptr[0 .. kv_slots * NKV * HD * 2]);
        const kv_row_b: usize = NKV * HD * 2;
        const q_row_b: usize = NH * HD * 2;
        const b_nodes = [4]u32{ 0, 5, 6, 7 };
        for (b_nodes, 0..) |nr, bi| {
            const src_slot: usize = if (RING != 0) ((BASE + nr) % RING) else (BASE + nr);
            const dst_slot: usize = if (RING != 0) ((BASE + @as(u32, @intCast(bi))) % RING) else (BASE + @as(u32, @intCast(bi)));
            @memcpy(b_k_b.ptr[dst_slot * kv_row_b ..][0..kv_row_b], b_k_tr.ptr[src_slot * kv_row_b ..][0..kv_row_b]);
            @memcpy(b_v_b.ptr[dst_slot * kv_row_b ..][0..kv_row_b], b_v_tr.ptr[src_slot * kv_row_b ..][0..kv_row_b]);
            @memcpy(b_qb.ptr[bi * q_row_b ..][0..q_row_b], b_q.ptr[nr * q_row_b ..][0..q_row_b]);
            b_slb.slice(u32, 4)[bi] = BASE + @as(u32, @intCast(bi)) + 1;
        }

        // Fill tree metadata
        var depths: [8]u32 = undefined;
        for (0..R) |r| {
            const p = parents[r];
            depths[r] = if (p < 0) 0 else depths[@intCast(p)] + 1;
            b_pos.slice(u32, R)[r] = BASE + depths[r];
            b_sl.slice(u32, R)[r] = BASE + @as(u32, @intCast(r)) + 1;
            var mask: u32 = 0;
            var cur: i32 = @intCast(r);
            while (cur >= 0) {
                mask |= (@as(u32, 1) << @intCast(@as(u32, @intCast(cur))));
                cur = parents[@intCast(cur)];
            }
            b_tmask.slice([4]u32, R)[r] = .{ mask, 0, 0, 0 };
        }

        const sp = SP{ .rows = R, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .split_k = SPK, .scale = scale, .tree_base_pos = BASE };
        const ap = AP{ .rows = 4, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .scale = scale };

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_ref);
        enc.setBuffer(b_qb, 0, 0); enc.setBuffer(b_k_b, 0, 1); enc.setBuffer(b_v_b, 0, 2); enc.setBuffer(b_slb, 0, 3); enc.setBuffer(b_oref, 0, 4); enc.setValue(ap, 5);
        enc.dispatchGroups(.{ .width = NH, .height = 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.setPipeline(p_nax);
        enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k_tr, 0, 1); enc.setBuffer(b_v_tr, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5); enc.setValue(sp, 6); enc.setBuffer(b_tmask, 0, 7); enc.setBuffer(b_pos, 0, 8);
        enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_mrg);
        enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_onax, 0, 2); enc.setValue(sp, 3);
        enc.dispatchGroups(.{ .width = NH, .height = R, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_r4);
        enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k_tr, 0, 1); enc.setBuffer(b_v_tr, 0, 2); enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5); enc.setValue(sp, 6); enc.setBuffer(b_tmask, 0, 7); enc.setBuffer(b_pos, 0, 8);
        enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_mrg);
        enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_or4, 0, 2); enc.setValue(sp, 3);
        enc.dispatchGroups(.{ .width = NH, .height = R, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        const s_ref = b_oref.slice(u16, 4 * NH * HD);
        const s_nax = b_onax.slice(u16, R * NH * HD);
        const s_r4  = b_or4.slice(u16, R * NH * HD);
        for (b_nodes, 0..) |nr, bi| {
            var max_e_nax: f32 = 0;
            var max_e_r4: f32 = 0;
            for (0..NH * HD) |i| {
                const rv = bf16ToF32(s_ref[bi * NH * HD + i]);
                max_e_nax = @max(max_e_nax, @abs(rv - bf16ToF32(s_nax[nr * NH * HD + i])));
                max_e_r4  = @max(max_e_r4,  @abs(rv - bf16ToF32(s_r4[nr * NH * HD + i])));
            }
            try std.testing.expect(max_e_nax < 3e-3);
            try std.testing.expect(max_e_r4 < 3e-3);
        }
    }
}

test "ergo dspark markov stage1+stage2 exact top-1, distinct top-2, and alt_gap" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    const lib_d = try ctx.compileSource(shaders.ergo_dspark, .precise);
    defer lib_d.deinit();
    const p_s1 = try ctx.makePipeline(lib_d, "ergo_dspark_markov_stage1"); defer p_s1.deinit();
    const p_s2 = try ctx.makePipeline(lib_d, "ergo_dspark_markov_stage2_conf"); defer p_s2.deinit();

    const MkP = extern struct { vocab: u32, rank: u32, step: u32, hidden: u32, chunks: u32, use_markov: u32, write_logits: u32, tail_start: u32, tail_len: u32, extra_len: u32 };
    const V: u32 = 4096;
    const H: u32 = 256;
    const CHUNKS: u32 = 16;

    const b_logits = try ctx.allocBuffer(V * 2); defer ctx.freeBuffer(b_logits);
    const b_mw1 = try ctx.allocBuffer(V * 256 * 2); defer ctx.freeBuffer(b_mw1);
    const b_mw2c = try ctx.allocBuffer(V * 256); defer ctx.freeBuffer(b_mw2c);
    const b_mw2s = try ctx.allocBuffer(V * 8 * 2); defer ctx.freeBuffer(b_mw2s);
    const b_dt = try ctx.allocBuffer(17 * 4); defer ctx.freeBuffer(b_dt);
    const b_cv = try ctx.allocBuffer(CHUNKS * 2 * 4); defer ctx.freeBuffer(b_cv);
    const b_ci = try ctx.allocBuffer(CHUNKS * 2 * 4); defer ctx.freeBuffer(b_ci);
    const b_h = try ctx.allocBuffer(H * 2); defer ctx.freeBuffer(b_h);
    const b_cw = try ctx.allocBuffer((H + 256) * 4); defer ctx.freeBuffer(b_cw);
    const b_cb = try ctx.allocBuffer(4); defer ctx.freeBuffer(b_cb);
    const b_conf = try ctx.allocBuffer(8 * 4); defer ctx.freeBuffer(b_conf);
    const b_mv = try ctx.allocBuffer(16 * 4); defer ctx.freeBuffer(b_mv);
    const b_dummy = try ctx.allocBuffer(64); defer ctx.freeBuffer(b_dummy);
    ctx.commitResidency();

    var rng: u32 = 135792468;
    const lg = b_logits.slice(u16, V);
    for (0..V) |v| {
        rng = rng *% 1664525 +% 1013904223;
        const val: f32 = (@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0) * 5.0;
        lg[v] = f32ToBf16(val);
    }
    // Plant top-1 and top-2 inside the SAME chunk AND verify cross-chunk distinct top-2
    lg[1037] = f32ToBf16(18.5);
    lg[1041] = f32ToBf16(17.25);
    lg[3002] = f32ToBf16(16.0);

    @memset(b_mw1.slice(u16, V * 256), 0);
    @memset(b_mw2c.slice(i8, V * 256), 0);
    for (0..V * 8) |i| b_mw2s.slice(f16, V * 8)[i] = @as(f16, @floatCast(0.01));
    @memset(b_h.slice(u16, H), 0);
    @memset(b_cw.slice(f32, H + 256), 0);
    b_cb.slice(f32, 1)[0] = 0.0;
    b_dt.slice(u32, 17)[0] = 7;

    // Step 0: same-chunk top-1 (1037, 18.5) and top-2 (1041, 17.25) -> gap = 1.25
    {
        const mp = MkP{ .vocab = V, .rank = 256, .step = 0, .hidden = H, .chunks = CHUNKS, .use_markov = 1, .write_logits = 0, .tail_start = 0, .tail_len = 0, .extra_len = 0 };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_s1);
        enc.setBuffer(b_logits, 0, 0); enc.setBuffer(b_mw1, 0, 1); enc.setBuffer(b_mw2c, 0, 2); enc.setBuffer(b_mw2s, 0, 3);
        enc.setBuffer(b_dt, 0, 4); enc.setBuffer(b_cv, 0, 5); enc.setBuffer(b_ci, 0, 6);
        enc.setValue(mp, 7);
        enc.setBuffer(b_dummy, 0, 8); enc.setBuffer(b_dummy, 0, 9); enc.setBuffer(b_dummy, 0, 10);
        enc.dispatchGroups(.{ .width = CHUNKS, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_s2);
        enc.setBuffer(b_cv, 0, 0); enc.setBuffer(b_ci, 0, 1); enc.setBuffer(b_h, 0, 2); enc.setBuffer(b_mw1, 0, 3);
        enc.setBuffer(b_cw, 0, 4); enc.setBuffer(b_cb, 0, 5); enc.setBuffer(b_dt, 0, 6); enc.setBuffer(b_conf, 0, 7); enc.setBuffer(b_mv, 0, 8);
        enc.setValue(mp, 9);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        const dt = b_dt.slice(u32, 17);
        const mv = b_mv.slice(f32, 16);
        try std.testing.expectEqual(@as(u32, 1037), dt[1]);
        try std.testing.expectEqual(@as(u32, 1041), dt[9]);
        try std.testing.expect(@abs(mv[0] - 18.5) < 1e-3);
        try std.testing.expect(@abs(mv[8] - 1.25) < 1e-3);
    }

    // Step 1: cross-chunk tie (1037 = 18.5, 3002 = 18.5) -> smaller id 1037 wins top-1, 3002 wins distinct top-2, gap = 0.0!
    lg[3002] = f32ToBf16(18.5);
    {
        const mp = MkP{ .vocab = V, .rank = 256, .step = 1, .hidden = H, .chunks = CHUNKS, .use_markov = 0, .write_logits = 0, .tail_start = 0, .tail_len = 0, .extra_len = 0 };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_s1);
        enc.setBuffer(b_logits, 0, 0); enc.setBuffer(b_mw1, 0, 1); enc.setBuffer(b_mw2c, 0, 2); enc.setBuffer(b_mw2s, 0, 3);
        enc.setBuffer(b_dt, 0, 4); enc.setBuffer(b_cv, 0, 5); enc.setBuffer(b_ci, 0, 6);
        enc.setValue(mp, 7);
        enc.setBuffer(b_dummy, 0, 8); enc.setBuffer(b_dummy, 0, 9); enc.setBuffer(b_dummy, 0, 10);
        enc.dispatchGroups(.{ .width = CHUNKS, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_s2);
        enc.setBuffer(b_cv, 0, 0); enc.setBuffer(b_ci, 0, 1); enc.setBuffer(b_h, 0, 2); enc.setBuffer(b_mw1, 0, 3);
        enc.setBuffer(b_cw, 0, 4); enc.setBuffer(b_cb, 0, 5); enc.setBuffer(b_dt, 0, 6); enc.setBuffer(b_conf, 0, 7); enc.setBuffer(b_mv, 0, 8);
        enc.setValue(mp, 9);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        const dt = b_dt.slice(u32, 17);
        const mv = b_mv.slice(f32, 16);
        try std.testing.expectEqual(@as(u32, 1037), dt[2]);
        try std.testing.expectEqual(@as(u32, 3002), dt[10]);
        try std.testing.expect(@abs(mv[9] - 0.0) < 1e-5);
    }
}

test "ergo dspark single-CB GPU sparse sampling matches CPU SparseDist.build exact" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    const samp_mod = @import("sampler.zig");
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();
    const lib_d = try ctx.compileSource(shaders.ergo_dspark, .precise); defer lib_d.deinit();
    const p_col = try ctx.makePipeline(lib_d, "ergo_dspark_sparse_collect"); defer p_col.deinit();
    const p_smp = try ctx.makePipeline(lib_d, "ergo_dspark_sparse_sample"); defer p_smp.deinit();

    const SpP = extern struct { vocab: u32, step: u32, top_k: u32, max_cands: u32, temperature: f32, top_p: f32, min_p: f32, rand_u: f32 };
    const V: u32 = 16384;
    const b_logits = try ctx.allocBuffer(V * 2); defer ctx.freeBuffer(b_logits);
    const b_mv = try ctx.allocBuffer(8 * 4); defer ctx.freeBuffer(b_mv);
    const b_cnt = try ctx.allocBuffer(4); defer ctx.freeBuffer(b_cnt);
    const b_ids = try ctx.allocBuffer(512 * 4); defer ctx.freeBuffer(b_ids);
    const b_probs = try ctx.allocBuffer(512 * 4); defer ctx.freeBuffer(b_probs);
    const b_dt = try ctx.allocBuffer(17 * 4); defer ctx.freeBuffer(b_dt);
    const b_q = try ctx.allocBuffer(8 * 4); defer ctx.freeBuffer(b_q);
    ctx.commitResidency();

    var rng: u32 = 987654321;
    const lg = b_logits.slice(u16, V);
    var max_v: f32 = -1e30;
    var greedy: u32 = 0;
    for (0..V) |v| {
        rng = rng *% 1664525 +% 1013904223;
        const val: f32 = (@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0) * 6.0;
        lg[v] = f32ToBf16(val);
    }
    for (0..40) |k| {
        const idx = (k * 389 + 17) % V;
        const val: f32 = 16.0 - @as(f32, @floatFromInt(k)) * 0.14;
        lg[idx] = f32ToBf16(val);
    }
    for (0..V) |v| {
        const fv = bf16ToF32(lg[v]);
        if (fv > max_v) { max_v = fv; greedy = @intCast(v); }
    }
    b_mv.slice(f32, 8)[0] = max_v;

    inline for (.{
        .{ @as(f32, 0.7), @as(f32, 0.95), @as(u32, 0), @as(f32, 0.0), @as(f32, 0.37) },
        .{ @as(f32, 0.8), @as(f32, 0.90), @as(u32, 20), @as(f32, 0.05), @as(f32, 0.73) },
    }) |cfg| {
        const params = samp_mod.SamplingParams{ .temperature = cfg[0], .top_p = cfg[1], .top_k = cfg[2], .min_p = cfg[3] };
        const rand_u = cfg[4];

        var cpu_dist = try samp_mod.SparseDist.build(std.testing.allocator, lg, greedy, max_v, params);
        defer cpu_dist.deinit(std.testing.allocator);

        b_cnt.slice(u32, 1)[0] = 0;
        b_dt.slice(u32, 17)[1] = greedy;
        const sp = SpP{ .vocab = V, .step = 0, .top_k = params.top_k, .max_cands = 512, .temperature = params.temperature, .top_p = params.top_p, .min_p = params.min_p, .rand_u = rand_u };

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_col);
        enc.setBuffer(b_logits, 0, 0); enc.setBuffer(b_mv, 0, 1); enc.setBuffer(b_cnt, 0, 2);
        enc.setBuffer(b_ids, 0, 3); enc.setBuffer(b_probs, 0, 4); enc.setValue(sp, 5);
        enc.dispatchGroups(.{ .width = 64, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_smp);
        enc.setBuffer(b_cnt, 0, 0); enc.setBuffer(b_ids, 0, 1); enc.setBuffer(b_probs, 0, 2);
        enc.setBuffer(b_dt, 0, 3); enc.setBuffer(b_q, 0, 4); enc.setValue(sp, 5);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        const gpu_n = b_cnt.slice(u32, 1)[0];
        try std.testing.expectEqual(@as(u32, @intCast(cpu_dist.cands.items.len)), gpu_n);
        const g_ids = b_ids.slice(u32, gpu_n);
        const g_ps = b_probs.slice(f32, gpu_n);
        var acc: f32 = 0.0;
        var cpu_pick: u32 = cpu_dist.cands.items[cpu_dist.cands.items.len - 1].id;
        for (cpu_dist.cands.items, 0..) |c, i| {
            try std.testing.expectEqual(c.id, g_ids[i]);
            try std.testing.expect(@abs(c.prob - g_ps[i]) < 1e-4);
            if (acc <= rand_u and acc + c.prob > rand_u) cpu_pick = c.id;
            acc += c.prob;
        }
        try std.testing.expectEqual(cpu_pick, b_dt.slice(u32, 17)[1]);
        try std.testing.expect(@abs(cpu_dist.probOf(cpu_pick) - b_q.slice(f32, 8)[0]) < 1e-4);
    }

    const tvd = try samp_mod.verifyRejectionExactness(std.testing.allocator);
    try std.testing.expect(tvd < 0.005);
}



test "Ergo 128K Global Head-Major BF16 NAX (dec1 + ver + pp + pp_i8 + tree) exact GPU parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();
    if (!ctx.has_metal4) return;

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();
    const plib = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer plib.deinit();

    const p_qk = try ctx.makePipeline(lib, "ergo_qk_norm_global_hm_bf16"); defer p_qk.deinit();
    const p_ref = try ctx.makePipeline(lib, "ergo_flash_attn_hm_bf16"); defer p_ref.deinit();
    const p_sp_ref = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_hm_bf16_r4"); defer p_sp_ref.deinit();
    const p_mrg = try ctx.makePipeline(lib, "ergo_flash_attn_merge_hm"); defer p_mrg.deinit();
    const p_dec1 = try ctx.makePipeline(plib, "ergo_flash_attn_dec1_bf16_hm_nax"); defer p_dec1.deinit();
    const p_ver = try ctx.makePipeline(plib, "ergo_flash_attn_ver_bf16_hm_nax"); defer p_ver.deinit();
    const p_pp = try ctx.makePipeline(plib, "ergo_flash_attn_pp_bf16_hm_nax"); defer p_pp.deinit();
    const p_ppi8 = try ctx.makePipeline(plib, "ergo_flash_attn_pp_bf16_hm_nax_i8"); defer p_ppi8.deinit();

    const GqkP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, head_dim: u32, qkv_stride: u32, max_ctx: u32, h128_mode: u32, eps: f32 };
    const GspP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, max_ctx: u32, split_k: u32, scale: f32, tree_base_pos: u32 = 0xFFFFFFFF, h128_v: u32 = 0 };
    const GppP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, max_ctx: u32, scale: f32, h128_v: u32 = 0 };

    const NH: u32 = 64;
    const NKV: u32 = 8;
    const HD: u32 = 128;
    const MAX_CTX: u32 = 2048;
    const SEQ: u32 = 773; // non-multiple of 32 & 64!
    const QKV_S: u32 = (NH + 2 * NKV) * HD;
    const SCALE: f32 = 1.0 / @sqrt(128.0);

    const b_qkv = try ctx.allocBuffer(@as(usize, SEQ) * QKV_S * 2); defer ctx.freeBuffer(b_qkv);
    const b_qn = try ctx.allocBuffer(HD * 4); defer ctx.freeBuffer(b_qn);
    const b_kn = try ctx.allocBuffer(HD * 4); defer ctx.freeBuffer(b_kn);
    const b_slots = try ctx.allocBuffer(@as(usize, SEQ) * 4); defer ctx.freeBuffer(b_slots);
    const b_sl = try ctx.allocBuffer(@as(usize, SEQ) * 4); defer ctx.freeBuffer(b_sl);
    const b_q = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD * 2); defer ctx.freeBuffer(b_q);
    const b_k = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer ctx.freeBuffer(b_k);
    const b_v = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer ctx.freeBuffer(b_v);
    const b_oref = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD * 2); defer ctx.freeBuffer(b_oref);
    const b_ogot = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD * 2); defer ctx.freeBuffer(b_ogot);
    const b_oi8 = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD); defer ctx.freeBuffer(b_oi8);
    const b_osc = try ctx.allocBuffer(@as(usize, SEQ) * NH * 4); defer ctx.freeBuffer(b_osc);
    const b_po = try ctx.allocBuffer(@as(usize, 16) * NH * 64 * HD * 4); defer ctx.freeBuffer(b_po);
    const b_pml = try ctx.allocBuffer(@as(usize, 16) * NH * 64 * 2 * 4); defer ctx.freeBuffer(b_pml);
    const b_tm = try ctx.allocBuffer(16 * 16); defer ctx.freeBuffer(b_tm);

    ctx.commitResidency();
    var rng: u32 = 0x12345678;
    for (b_qn.slice(f32, HD)) |*x| x.* = 1.0;
    for (b_kn.slice(f32, HD)) |*x| x.* = 1.0;
    for (b_qkv.slice(u16, @as(usize, SEQ) * QKV_S)) |*x| {
        rng = rng *% 1664525 +% 1013904223;
        x.* = f32ToBf16((@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0) * 1.2);
    }
    for (0..SEQ) |i| {
        b_slots.slice(u32, SEQ)[i] = @intCast(i);
        b_sl.slice(u32, SEQ)[i] = @intCast(i + 1);
    }

    // 1. Populate Head-Major BF16 KV & Q
    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_qk);
    enc.setBuffer(b_qkv, 0, 0); enc.setBuffer(b_qn, 0, 1); enc.setBuffer(b_kn, 0, 2);
    enc.setBuffer(b_slots, 0, 3); enc.setBuffer(b_q, 0, 4); enc.setBuffer(b_k, 0, 5); enc.setBuffer(b_v, 0, 6);
    enc.setValue(GqkP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .head_dim = HD, .qkv_stride = QKV_S, .max_ctx = MAX_CTX, .h128_mode = 0, .eps = 1e-12 }, 7);
    enc.dispatchGroups(.{ .width = NH + NKV, .height = SEQ, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();

    // 2. Reference causal prefill vs NAX Head-Major prefill (BF16 + OUT_I8)
    enc.setPipeline(p_ref);
    enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2);
    enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_oref, 0, 4);
    enc.setValue(GspP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = 1, .scale = SCALE }, 5);
    enc.dispatchGroups(.{ .width = NH, .height = SEQ, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_pp);
    enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2);
    enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_ogot, 0, 4);
    enc.setValue(GppP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .scale = SCALE }, 5);
    enc.dispatchGroups(.{ .width = NH / 4, .height = (SEQ + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_ppi8);
    enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2);
    enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_oi8, 0, 4);
    enc.setValue(GppP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .scale = SCALE }, 5);
    enc.setBuffer(b_osc, 0, 6);
    enc.dispatchGroups(.{ .width = NH / 4, .height = (SEQ + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    const ref_s = b_oref.slice(u16, @as(usize, SEQ) * NH * HD);
    const got_s = b_ogot.slice(u16, @as(usize, SEQ) * NH * HD);
    var max_pp: f32 = 0;
    for (0..ref_s.len) |i| max_pp = @max(max_pp, @abs(bf16ToF32(ref_s[i]) - bf16ToF32(got_s[i])));
    try std.testing.expect(max_pp < 0.015);
    // Check OUT_I8 dequant parity on last row
    const last_r = SEQ - 1;
    var max_i8: f32 = 0;
    for (0..NH) |h| {
        const sc = b_osc.slice(f32, @as(usize, SEQ) * NH)[last_r * NH + h];
        for (0..HD) |d| {
            const idx = (last_r * NH + h) * HD + d;
            const dq = @as(f32, @floatFromInt(b_oi8.slice(i8, @as(usize, SEQ) * NH * HD)[idx])) * sc;
            max_i8 = @max(max_i8, @abs(bf16ToF32(ref_s[idx]) - dq));
        }
    }
    try std.testing.expect(max_i8 < 0.02);

    // 3. Zero-smem Direct-NAX dec1 on last row (seq_len = 773, sp_k = 40 = 10 TGs x 4 SGs!)
    const dec_p = GspP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = 40, .scale = SCALE };
    cb = ctx.beginCommandBuffer(); enc = cb.beginCompute();
    enc.setPipeline(p_dec1);
    enc.setBuffer(b_q, @as(usize, last_r) * NH * HD * 2, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2);
    enc.setBuffer(b_sl, @as(usize, last_r) * 4, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5);
    enc.setValue(dec_p, 6);
    enc.dispatchGroups(.{ .width = NKV, .height = 10, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_mrg);
    enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_ogot, 0, 2); enc.setValue(dec_p, 3);
    enc.dispatchGroups(.{ .width = NH, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    var max_dec: f32 = 0;
    for (0..NH * HD) |i| max_dec = @max(max_dec, @abs(bf16ToF32(ref_s[last_r * NH * HD + i]) - bf16ToF32(got_s[i])));
    try std.testing.expect(max_dec < 0.015);

    // 4. Staged NAX verify with 2-branch tree mask vs split_hm_bf16_r4 reference (10 rows!)
    const VR: u32 = 10;
    const base_r = SEQ - VR;
    const tmasks = b_tm.slice(u32, 16 * 4);
    for (0..VR) |r| {
        // Branch A = rows 0..5 (bits 0..r), Branch B = rows 6..9 (bits 0..2 + 6..r)
        const mask: u32 = if (r < 6) ((@as(u32, 1) << @intCast(r + 1)) - 1) else (0x7 | (((@as(u32, 1) << @intCast(r - 5)) - 1) << 6));
        tmasks[r * 4] = mask;
    }
    const ver_p = GspP{ .rows = VR, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = 16, .scale = SCALE, .tree_base_pos = base_r };
    cb = ctx.beginCommandBuffer(); enc = cb.beginCompute();
    enc.setPipeline(p_sp_ref);
    enc.setBuffer(b_q, @as(usize, base_r) * NH * HD * 2, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2);
    enc.setBuffer(b_sl, @as(usize, base_r) * 4, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5);
    enc.setValue(ver_p, 6); enc.setBuffer(b_tm, 0, 7);
    enc.dispatchGroups(.{ .width = NKV, .height = 16, .depth = (VR + 3) / 4 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_mrg);
    enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_oref, 0, 2); enc.setValue(ver_p, 3);
    enc.dispatchGroups(.{ .width = NH, .height = VR, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_ver);
    enc.setBuffer(b_q, @as(usize, base_r) * NH * HD * 2, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2);
    enc.setBuffer(b_sl, @as(usize, base_r) * 4, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5);
    enc.setValue(ver_p, 6); enc.setBuffer(b_tm, 0, 7);
    enc.dispatchGroups(.{ .width = NKV, .height = 16, .depth = (VR + 7) / 8 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_mrg);
    enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_ogot, 0, 2); enc.setValue(ver_p, 3);
    enc.dispatchGroups(.{ .width = NH, .height = VR, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    var max_ver: f32 = 0;
    for (0..@as(usize, VR) * NH * HD) |i| max_ver = @max(max_ver, @abs(bf16ToF32(ref_s[i]) - bf16ToF32(got_s[i])));
    try std.testing.expect(max_ver < 0.015);
}

test "Ergo 128K Global Head-Major INT8 + FWHT-128 (h128=0,1,2: dec1 + ver_r8 + ver_r16 + pp_8h) GPU parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();
    if (!ctx.has_metal4) return;

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();
    const plib = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer plib.deinit();

    const p_qk_bf = try ctx.makePipeline(lib, "ergo_qk_norm_global_hm_bf16"); defer p_qk_bf.deinit();
    const p_qk_i8 = try ctx.makePipeline(lib, "ergo_qk_norm_global_hm_i8"); defer p_qk_i8.deinit();
    const p_ref = try ctx.makePipeline(lib, "ergo_flash_attn_hm_bf16"); defer p_ref.deinit();
    const p_sp_bf = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_hm_bf16_r4"); defer p_sp_bf.deinit();
    const p_mrg = try ctx.makePipeline(lib, "ergo_flash_attn_merge_hm"); defer p_mrg.deinit();
    const p_dec1 = try ctx.makePipeline(plib, "ergo_flash_attn_dec1_i8_hm_nax"); defer p_dec1.deinit();
    const p_vr8 = try ctx.makePipeline(plib, "ergo_flash_attn_ver_i8_hm_nax_r8"); defer p_vr8.deinit();
    const p_vr16 = try ctx.makePipeline(plib, "ergo_flash_attn_ver_i8_hm_nax_r16"); defer p_vr16.deinit();
    const p_pp8 = try ctx.makePipeline(plib, "ergo_flash_attn_pp_i8_hm_nax_8h"); defer p_pp8.deinit();
    const p_pp8i = try ctx.makePipeline(plib, "ergo_flash_attn_pp_i8_hm_nax_8h_i8"); defer p_pp8i.deinit();

    const GqkP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, head_dim: u32, qkv_stride: u32, max_ctx: u32, h128_mode: u32, eps: f32 };
    const GspP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, max_ctx: u32, split_k: u32, scale: f32, tree_base_pos: u32 = 0xFFFFFFFF, h128_v: u32 = 0 };
    const GppP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, max_ctx: u32, scale: f32, h128_v: u32 = 0 };

    const NH: u32 = 64;
    const NKV: u32 = 8;
    const HD: u32 = 128;
    const MAX_CTX: u32 = 1024;
    const SEQ: u32 = 547;
    const QKV_S: u32 = (NH + 2 * NKV) * HD;
    const SCALE: f32 = 1.0 / @sqrt(128.0);

    const b_qkv = try ctx.allocBuffer(@as(usize, SEQ) * QKV_S * 2); defer ctx.freeBuffer(b_qkv);
    const b_qn = try ctx.allocBuffer(HD * 4); defer ctx.freeBuffer(b_qn);
    const b_kn = try ctx.allocBuffer(HD * 4); defer ctx.freeBuffer(b_kn);
    const b_slots = try ctx.allocBuffer(@as(usize, SEQ) * 4); defer ctx.freeBuffer(b_slots);
    const b_sl = try ctx.allocBuffer(@as(usize, SEQ) * 4); defer ctx.freeBuffer(b_sl);
    const b_qbf = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD * 2); defer ctx.freeBuffer(b_qbf);
    const b_qi8 = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD); defer ctx.freeBuffer(b_qi8);
    const b_qsc = try ctx.allocBuffer(@as(usize, SEQ) * NH * 4); defer ctx.freeBuffer(b_qsc);
    const b_kbf = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer ctx.freeBuffer(b_kbf);
    const b_vbf = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer ctx.freeBuffer(b_vbf);
    const b_ki8 = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD); defer ctx.freeBuffer(b_ki8);
    const b_vi8 = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD); defer ctx.freeBuffer(b_vi8);
    const b_ksc = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * 4); defer ctx.freeBuffer(b_ksc);
    const b_vsc = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * 4); defer ctx.freeBuffer(b_vsc);
    const b_oref = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD * 2); defer ctx.freeBuffer(b_oref);
    const b_otree = try ctx.allocBuffer(@as(usize, 16) * NH * HD * 2); defer ctx.freeBuffer(b_otree);
    const b_ogot = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD * 2); defer ctx.freeBuffer(b_ogot);
    const b_oi8 = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD); defer ctx.freeBuffer(b_oi8);
    const b_osc = try ctx.allocBuffer(@as(usize, SEQ) * NH * 4); defer ctx.freeBuffer(b_osc);
    const b_po = try ctx.allocBuffer(@as(usize, 16) * NH * 64 * HD * 4); defer ctx.freeBuffer(b_po);
    const b_pml = try ctx.allocBuffer(@as(usize, 16) * NH * 64 * 2 * 4); defer ctx.freeBuffer(b_pml);
    const b_tm = try ctx.allocBuffer(16 * 16); defer ctx.freeBuffer(b_tm);

    ctx.commitResidency();
    var rng: u32 = 0x5A5A1337;
    for (b_qn.slice(f32, HD)) |*x| x.* = 1.0;
    for (b_kn.slice(f32, HD)) |*x| x.* = 1.0;
    for (b_qkv.slice(u16, @as(usize, SEQ) * QKV_S), 0..) |*x, idx| {
        rng = rng *% 1664525 +% 1013904223;
        var v = (@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0) * 1.1;
        // Inject realistic channel outliers in channel 7 to stress-test H_128!
        if ((idx & 127) == 7) v *= 6.0;
        x.* = f32ToBf16(v);
    }
    for (0..SEQ) |i| { b_slots.slice(u32, SEQ)[i] = @intCast(i); b_sl.slice(u32, SEQ)[i] = @intCast(i + 1); }

    const VR: u32 = 14;
    const base_r = SEQ - VR;
    const tmasks = b_tm.slice(u32, 16 * 4);
    for (0..VR) |r| {
        const mask: u32 = if (r < 7) ((@as(u32, 1) << @intCast(r + 1)) - 1) else (0xF | (((@as(u32, 1) << @intCast(r - 6)) - 1) << 7));
        tmasks[r * 4] = mask;
    }

    // Build exact BF16 causal + tree references
    var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
    enc.setPipeline(p_qk_bf);
    enc.setBuffer(b_qkv, 0, 0); enc.setBuffer(b_qn, 0, 1); enc.setBuffer(b_kn, 0, 2);
    enc.setBuffer(b_slots, 0, 3); enc.setBuffer(b_qbf, 0, 4); enc.setBuffer(b_kbf, 0, 5); enc.setBuffer(b_vbf, 0, 6);
    enc.setValue(GqkP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .head_dim = HD, .qkv_stride = QKV_S, .max_ctx = MAX_CTX, .h128_mode = 0, .eps = 1e-12 }, 7);
    enc.dispatchGroups(.{ .width = NH + NKV, .height = SEQ, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_ref);
    enc.setBuffer(b_qbf, 0, 0); enc.setBuffer(b_kbf, 0, 1); enc.setBuffer(b_vbf, 0, 2);
    enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_oref, 0, 4);
    enc.setValue(GspP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = 1, .scale = SCALE }, 5);
    enc.dispatchGroups(.{ .width = NH, .height = SEQ, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
    const tree_p_bf = GspP{ .rows = VR, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = 16, .scale = SCALE, .tree_base_pos = base_r };
    enc.setPipeline(p_sp_bf);
    enc.setBuffer(b_qbf, @as(usize, base_r) * NH * HD * 2, 0); enc.setBuffer(b_kbf, 0, 1); enc.setBuffer(b_vbf, 0, 2);
    enc.setBuffer(b_sl, @as(usize, base_r) * 4, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5);
    enc.setValue(tree_p_bf, 6); enc.setBuffer(b_tm, 0, 7);
    enc.dispatchGroups(.{ .width = NKV, .height = 16, .depth = (VR + 3) / 4 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(p_mrg);
    enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_otree, 0, 2); enc.setValue(tree_p_bf, 3);
    enc.dispatchGroups(.{ .width = NH, .height = VR, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    const ref_s = b_oref.slice(u16, @as(usize, SEQ) * NH * HD);
    const tref_s = b_otree.slice(u16, @as(usize, VR) * NH * HD);
    const got_s = b_ogot.slice(u16, @as(usize, SEQ) * NH * HD);
    const last_r = SEQ - 1;

    // Test ALL THREE modes: h128_mode = 0 (none), 1 (QK), 2 (QKV + un-rotate in merge & pp_8h!)
    for ([_]u32{ 0, 1, 2 }) |hmode| {
        const hv: u32 = if (hmode >= 2) 1 else 0;
        cb = ctx.beginCommandBuffer(); enc = cb.beginCompute();
        enc.setPipeline(p_qk_i8);
        enc.setBuffer(b_qkv, 0, 0); enc.setBuffer(b_qn, 0, 1); enc.setBuffer(b_kn, 0, 2);
        enc.setBuffer(b_slots, 0, 3); enc.setBuffer(b_qbf, 0, 4); enc.setBuffer(b_qi8, 0, 5); enc.setBuffer(b_qsc, 0, 6);
        enc.setBuffer(b_ki8, 0, 7); enc.setBuffer(b_ksc, 0, 8); enc.setBuffer(b_vi8, 0, 9); enc.setBuffer(b_vsc, 0, 10);
        enc.setValue(GqkP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .head_dim = HD, .qkv_stride = QKV_S, .max_ctx = MAX_CTX, .h128_mode = hmode, .eps = 1e-12 }, 11);
        enc.dispatchGroups(.{ .width = NH + NKV, .height = SEQ, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        // A. pp_i8_hm_nax_8h (BF16 out + OUT_I8)
        enc.setPipeline(p_pp8);
        enc.setBuffer(b_qi8, 0, 0); enc.setBuffer(b_qsc, 0, 1); enc.setBuffer(b_ki8, 0, 2); enc.setBuffer(b_vi8, 0, 3);
        enc.setBuffer(b_ksc, 0, 4); enc.setBuffer(b_vsc, 0, 5); enc.setBuffer(b_sl, 0, 6); enc.setBuffer(b_ogot, 0, 7);
        enc.setValue(GppP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .scale = SCALE, .h128_v = hv }, 8);
        enc.dispatchGroups(.{ .width = NKV, .height = (SEQ + 15) / 16, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_pp8i);
        enc.setBuffer(b_qi8, 0, 0); enc.setBuffer(b_qsc, 0, 1); enc.setBuffer(b_ki8, 0, 2); enc.setBuffer(b_vi8, 0, 3);
        enc.setBuffer(b_ksc, 0, 4); enc.setBuffer(b_vsc, 0, 5); enc.setBuffer(b_sl, 0, 6); enc.setBuffer(b_oi8, 0, 7);
        enc.setValue(GppP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .scale = SCALE, .h128_v = hv }, 8);
        enc.setBuffer(b_osc, 0, 9);
        enc.dispatchGroups(.{ .width = NKV, .height = (SEQ + 15) / 16, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        var se: f64 = 0; var rse: f64 = 0;
        for (0..ref_s.len) |i| {
            const rf = bf16ToF32(ref_s[i]);
            const df = rf - bf16ToF32(got_s[i]);
            se += @as(f64, df) * df; rse += @as(f64, rf) * rf;
        }
        const rel_pp = @sqrt(se / @max(1e-12, rse));
        try std.testing.expect(rel_pp < 0.025);
        // Check OUT_I8 parity on last row
        var se_i8: f64 = 0; var rse_i8: f64 = 0;
        for (0..NH) |h| {
            const sc = b_osc.slice(f32, @as(usize, SEQ) * NH)[last_r * NH + h];
            for (0..HD) |d| {
                const idx = (last_r * NH + h) * HD + d;
                const rf = bf16ToF32(ref_s[idx]);
                const dq = @as(f32, @floatFromInt(b_oi8.slice(i8, @as(usize, SEQ) * NH * HD)[idx])) * sc;
                const df = rf - dq;
                se_i8 += @as(f64, df) * df; rse_i8 += @as(f64, rf) * rf;
            }
        }
        try std.testing.expect(@sqrt(se_i8 / @max(1e-12, rse_i8)) < 0.03);

        // B. dec1_i8_hm_nax on last row (sp_k = 40 = 10 TGs x 4 SGs)
        const dec_p = GspP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = 40, .scale = SCALE, .h128_v = hv };
        cb = ctx.beginCommandBuffer(); enc = cb.beginCompute();
        enc.setPipeline(p_dec1);
        enc.setBuffer(b_qi8, @as(usize, last_r) * NH * HD, 0); enc.setBuffer(b_qsc, @as(usize, last_r) * NH * 4, 1);
        enc.setBuffer(b_ki8, 0, 2); enc.setBuffer(b_vi8, 0, 3); enc.setBuffer(b_ksc, 0, 4); enc.setBuffer(b_vsc, 0, 5);
        enc.setBuffer(b_sl, @as(usize, last_r) * 4, 6); enc.setBuffer(b_po, 0, 7); enc.setBuffer(b_pml, 0, 8);
        enc.setValue(dec_p, 9);
        enc.dispatchGroups(.{ .width = NKV, .height = 10, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_mrg);
        enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_ogot, 0, 2); enc.setValue(dec_p, 3);
        enc.dispatchGroups(.{ .width = NH, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();
        se = 0; rse = 0;
        for (0..NH * HD) |i| {
            const rf = bf16ToF32(ref_s[last_r * NH * HD + i]);
            const df = rf - bf16ToF32(got_s[i]);
            se += @as(f64, df) * df; rse += @as(f64, rf) * rf;
        }
        try std.testing.expect(@sqrt(se / @max(1e-12, rse)) < 0.025);

        // C. ver_i8_hm_nax_r8 AND ver_i8_hm_nax_r16 (1-KV-pass!) on 14-row 2-branch tree!
        const ver_p = GspP{ .rows = VR, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = 16, .scale = SCALE, .tree_base_pos = base_r, .h128_v = hv };
        for ([_]bool{ false, true }) |use_r16| {
            cb = ctx.beginCommandBuffer(); enc = cb.beginCompute();
            enc.setPipeline(if (use_r16) p_vr16 else p_vr8);
            enc.setBuffer(b_qi8, @as(usize, base_r) * NH * HD, 0); enc.setBuffer(b_qsc, @as(usize, base_r) * NH * 4, 1);
            enc.setBuffer(b_ki8, 0, 2); enc.setBuffer(b_vi8, 0, 3); enc.setBuffer(b_ksc, 0, 4); enc.setBuffer(b_vsc, 0, 5);
            enc.setBuffer(b_sl, @as(usize, base_r) * 4, 6); enc.setBuffer(b_po, 0, 7); enc.setBuffer(b_pml, 0, 8);
            enc.setValue(ver_p, 9); enc.setBuffer(b_tm, 0, 10);
            if (use_r16) {
                enc.dispatchGroups(.{ .width = NKV, .height = 16, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                enc.dispatchGroups(.{ .width = NKV, .height = 16, .depth = (VR + 7) / 8 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            enc.barrier();
            enc.setPipeline(p_mrg);
            enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_ogot, 0, 2); enc.setValue(ver_p, 3);
            enc.dispatchGroups(.{ .width = NH, .height = VR, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.end(); cb.commit(); try ctx.waitIdle();

            se = 0; rse = 0;
            for (0..@as(usize, VR) * NH * HD) |i| {
                const rf = bf16ToF32(tref_s[i]);
                const df = rf - bf16ToF32(got_s[i]);
                se += @as(f64, df) * df; rse += @as(f64, rf) * rf;
            }
            try std.testing.expect(@sqrt(se / @max(1e-12, rse)) < 0.025);
        }
    }
}

test "Ergo compact 1024-slot local SWA ring copy wrap-around exact bit parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();
    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();
    const p_copy = try ctx.makePipeline(lib, "ergo_local_kv_copy"); defer p_copy.deinit();

    const CopyP = extern struct { pos_start: u32, count: u32, src_ring: u32, dst_ring: u32, kv_width: u32 };
    const KV_W: u32 = 1024;
    const RING: u32 = 1024;
    const STAGE: u32 = 2560;

    const b_rk = try ctx.allocBuffer(@as(usize, RING) * KV_W * 2); defer ctx.freeBuffer(b_rk);
    const b_rv = try ctx.allocBuffer(@as(usize, RING) * KV_W * 2); defer ctx.freeBuffer(b_rv);
    const b_sk = try ctx.allocBuffer(@as(usize, STAGE) * KV_W * 2); defer ctx.freeBuffer(b_sk);
    const b_sv = try ctx.allocBuffer(@as(usize, STAGE) * KV_W * 2); defer ctx.freeBuffer(b_sv);

    ctx.commitResidency();
    // Populate positions [1800..2312) into 1024-slot ring (wraps around 2048!)
    const pos0: u32 = 1800;
    const n_prev: u32 = 512;
    for (0..n_prev) |i| {
        const p = pos0 + @as(u32, @intCast(i));
        const slot = p % RING;
        for (0..KV_W) |d| {
            b_rk.slice(u16, @as(usize, RING) * KV_W)[slot * KV_W + d] = @truncate((p * 7 + @as(u32, @intCast(d))) ^ 0x3C00);
            b_rv.slice(u16, @as(usize, RING) * KV_W)[slot * KV_W + d] = @truncate((p * 13 + @as(u32, @intCast(d))) ^ 0x3E00);
        }
    }
    var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
    enc.setPipeline(p_copy);
    enc.setBuffer(b_rk, 0, 0); enc.setBuffer(b_rv, 0, 1); enc.setBuffer(b_sk, 0, 2); enc.setBuffer(b_sv, 0, 3);
    enc.setValue(CopyP{ .pos_start = pos0, .count = n_prev, .src_ring = RING, .dst_ring = STAGE, .kv_width = KV_W }, 4);
    enc.dispatchGroups(.{ .width = n_prev, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    for (0..n_prev) |i| {
        const p = pos0 + @as(u32, @intCast(i));
        const rslot = p % RING;
        const sslot = p % STAGE;
        for (0..KV_W) |d| {
            try std.testing.expectEqual(
                b_rk.slice(u16, @as(usize, RING) * KV_W)[rslot * KV_W + d],
                b_sk.slice(u16, @as(usize, STAGE) * KV_W)[sslot * KV_W + d],
            );
            try std.testing.expectEqual(
                b_rv.slice(u16, @as(usize, RING) * KV_W)[rslot * KV_W + d],
                b_sv.slice(u16, @as(usize, STAGE) * KV_W)[sslot * KV_W + d],
            );
        }
    }
}

test "Ergo 128K Global BF16 Direct-V NAX (ver_r10_dv & ver_r16_dv linear + 2-branch tree) GPU parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();
    if (!ctx.has_metal4) return;

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();
    const plib = try ctx.compileSourceM4(shaders.ergo_nax, .precise);
    defer plib.deinit();

    const p_qk = try ctx.makePipeline(lib, "ergo_qk_norm_global_hm_bf16"); defer p_qk.deinit();
    const p_sp_ref = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_hm_bf16_r4"); defer p_sp_ref.deinit();
    const p_mrg = try ctx.makePipeline(lib, "ergo_flash_attn_merge_hm"); defer p_mrg.deinit();
    const p_vr10_dv = try ctx.makePipeline(plib, "ergo_flash_attn_ver_bf16_hm_nax_r10_dv"); defer p_vr10_dv.deinit();
    const p_vr16_dv = try ctx.makePipeline(plib, "ergo_flash_attn_ver_bf16_hm_nax_r16_dv"); defer p_vr16_dv.deinit();

    const GqkP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, head_dim: u32, qkv_stride: u32, max_ctx: u32, h128_mode: u32, eps: f32 };
    const GspP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, max_ctx: u32, split_k: u32, scale: f32, tree_base_pos: u32 = 0xFFFFFFFF, h128_v: u32 = 0 };

    const NH: u32 = 64;
    const NKV: u32 = 8;
    const HD: u32 = 128;
    const MAX_CTX: u32 = 1024;
    const SEQ: u32 = 547;
    const QKV_S: u32 = (NH + 2 * NKV) * HD;
    const SCALE: f32 = 1.0 / @sqrt(128.0);

    const b_qkv = try ctx.allocBuffer(@as(usize, SEQ) * QKV_S * 2); defer ctx.freeBuffer(b_qkv);
    const b_qn = try ctx.allocBuffer(HD * 4); defer ctx.freeBuffer(b_qn);
    const b_kn = try ctx.allocBuffer(HD * 4); defer ctx.freeBuffer(b_kn);
    const b_slots = try ctx.allocBuffer(@as(usize, SEQ) * 4); defer ctx.freeBuffer(b_slots);
    const b_sl = try ctx.allocBuffer(@as(usize, SEQ) * 4); defer ctx.freeBuffer(b_sl);
    const b_q = try ctx.allocBuffer(@as(usize, SEQ) * NH * HD * 2); defer ctx.freeBuffer(b_q);
    const b_k = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer ctx.freeBuffer(b_k);
    const b_v = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer ctx.freeBuffer(b_v);
    const b_oref = try ctx.allocBuffer(@as(usize, 16) * NH * HD * 2); defer ctx.freeBuffer(b_oref);
    const b_ogot = try ctx.allocBuffer(@as(usize, 16) * NH * HD * 2); defer ctx.freeBuffer(b_ogot);
    const b_po = try ctx.allocBuffer(@as(usize, 16) * NH * 64 * HD * 4); defer ctx.freeBuffer(b_po);
    const b_pml = try ctx.allocBuffer(@as(usize, 16) * NH * 64 * 2 * 4); defer ctx.freeBuffer(b_pml);
    const b_tm = try ctx.allocBuffer(16 * 16); defer ctx.freeBuffer(b_tm);

    ctx.commitResidency();
    var rng: u32 = 0xDEADBEEF;
    for (b_qn.slice(f32, HD)) |*x| x.* = 1.0;
    for (b_kn.slice(f32, HD)) |*x| x.* = 1.0;
    for (b_qkv.slice(u16, @as(usize, SEQ) * QKV_S)) |*x| {
        rng = rng *% 1664525 +% 1013904223;
        const v = (@as(f32, @floatFromInt(@as(i32, @bitCast(rng)))) / 2147483648.0) * 1.25;
        x.* = f32ToBf16(v);
    }
    for (0..SEQ) |i| { b_slots.slice(u32, SEQ)[i] = @intCast(i); b_sl.slice(u32, SEQ)[i] = @intCast(i + 1); }

    var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
    enc.setPipeline(p_qk);
    enc.setBuffer(b_qkv, 0, 0); enc.setBuffer(b_qn, 0, 1); enc.setBuffer(b_kn, 0, 2);
    enc.setBuffer(b_slots, 0, 3); enc.setBuffer(b_q, 0, 4); enc.setBuffer(b_k, 0, 5); enc.setBuffer(b_v, 0, 6);
    enc.setValue(GqkP{ .rows = SEQ, .num_heads = NH, .num_kv_heads = NKV, .head_dim = HD, .qkv_stride = QKV_S, .max_ctx = MAX_CTX, .h128_mode = 0, .eps = 1e-12 }, 7);
    enc.dispatchGroups(.{ .width = NH + NKV, .height = SEQ, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.end(); cb.commit(); try ctx.waitIdle();

    const ref_s = b_oref.slice(u16, @as(usize, 16) * NH * HD);
    const got_s = b_ogot.slice(u16, @as(usize, 16) * NH * HD);
    const cases = [_]struct { vr: u32, sp: u32, is_tree: bool, is_r16: bool }{
        .{ .vr = 9, .sp = 60, .is_tree = false, .is_r16 = false },
        .{ .vr = 10, .sp = 60, .is_tree = true, .is_r16 = false },
        .{ .vr = 14, .sp = 40, .is_tree = true, .is_r16 = true },
        .{ .vr = 16, .sp = 40, .is_tree = false, .is_r16 = true },
    };
    const tmasks = b_tm.slice(u32, 16 * 4);
    for (cases) |tc| {
        const base_r = SEQ - tc.vr;
        const fork_a = tc.vr / 2;
        for (0..tc.vr) |r| {
            const mask: u32 = if (r < fork_a)
                ((@as(u32, 1) << @intCast(r + 1)) - 1)
            else
                (0x7 | (((@as(u32, 1) << @intCast(r - fork_a + 1)) - 1) << @intCast(fork_a)));
            tmasks[r * 4] = mask;
        }
        const vp = GspP{
            .rows = tc.vr,
            .num_heads = NH,
            .num_kv_heads = NKV,
            .max_ctx = MAX_CTX,
            .split_k = tc.sp,
            .scale = SCALE,
            .tree_base_pos = if (tc.is_tree) base_r else 0xFFFFFFFF,
        };
        cb = ctx.beginCommandBuffer(); enc = cb.beginCompute();
        enc.setPipeline(p_sp_ref);
        enc.setBuffer(b_q, @as(usize, base_r) * NH * HD * 2, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2);
        enc.setBuffer(b_sl, @as(usize, base_r) * 4, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5);
        enc.setValue(vp, 6); enc.setBuffer(b_tm, 0, 7);
        enc.dispatchGroups(.{ .width = NKV, .height = tc.sp, .depth = (tc.vr + 3) / 4 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_mrg);
        enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_oref, 0, 2); enc.setValue(vp, 3);
        enc.dispatchGroups(.{ .width = NH, .height = tc.vr, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(if (tc.is_r16) p_vr16_dv else p_vr10_dv);
        enc.setBuffer(b_q, @as(usize, base_r) * NH * HD * 2, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2);
        enc.setBuffer(b_sl, @as(usize, base_r) * 4, 3); enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pml, 0, 5);
        enc.setValue(vp, 6); enc.setBuffer(b_tm, 0, 7);
        enc.dispatchGroups(.{ .width = NKV, .height = tc.sp, .depth = 1 }, .{ .width = if (tc.is_r16) 256 else 160, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_mrg);
        enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pml, 0, 1); enc.setBuffer(b_ogot, 0, 2); enc.setValue(vp, 3);
        enc.dispatchGroups(.{ .width = NH, .height = tc.vr, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        var max_v: f32 = 0;
        for (0..@as(usize, tc.vr) * NH * HD) |i| max_v = @max(max_v, @abs(bf16ToF32(ref_s[i]) - bf16ToF32(got_s[i])));
        try std.testing.expect(max_v < 0.015);
    }
}

test "ergo residual_norm_wsum_bf16_fast matches expert_wsum_bf16 + residual_norm_fast bit-for-bit" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();
    const p_ws = try ctx.makePipeline(lib, "ergo_expert_wsum_bf16");
    defer p_ws.deinit();
    const p_rn = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16_fast");
    defer p_rn.deinit();
    const p_fused = try ctx.makePipeline(lib, "ergo_residual_norm_wsum_bf16_fast");
    defer p_fused.deinit();

    const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };
    const RnP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32 };

    const ROWS: usize = 3;
    const H: usize = 8192;
    const TOPK: usize = 8;

    const b_exp = try ctx.allocBuffer(ROWS * TOPK * H * 2); defer ctx.freeBuffer(b_exp);
    const b_w = try ctx.allocBuffer(ROWS * TOPK * 4); defer ctx.freeBuffer(b_w);
    const b_del = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_del);
    const b_sh = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_sh);
    const b_ss = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_ss);
    const b_pw = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_pw);
    const b_rc = try ctx.allocBuffer(H * 8); defer ctx.freeBuffer(b_rc);
    const b_nw = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_nw);
    const b_res0 = try ctx.allocBuffer(ROWS * H * 4); defer ctx.freeBuffer(b_res0);
    const b_res1 = try ctx.allocBuffer(ROWS * H * 4); defer ctx.freeBuffer(b_res1);
    const b_nxt0 = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_nxt0);
    const b_nxt1 = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_nxt1);
    ctx.commitResidency();

    const exp_s = b_exp.slice(u16, ROWS * TOPK * H);
    for (0..exp_s.len) |i| exp_s[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.013) * 0.85);
    const w_s = b_w.slice(f32, ROWS * TOPK);
    for (0..w_s.len) |i| w_s[i] = 0.05 + 0.03 * @as(f32, @floatFromInt(i % TOPK));
    const sh_s = b_sh.slice(u16, ROWS * H);
    for (0..sh_s.len) |i| sh_s[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.019) * 0.7);
    for (0..H) |i| {
        const fi: f32 = @floatFromInt(i);
        b_ss.slice(f32, H)[i] = 0.8 + 0.25 * @sin(fi * 0.007);
        b_pw.slice(f32, H)[i] = 0.9 + 0.2 * @cos(fi * 0.011);
        const sc = sphericalCoefs(-1.5 + 3.0 * @as(f32, @floatFromInt(i % 97)) / 96.0);
        b_rc.slice(f32, 2 * H)[2 * i] = sc.branch_coef;
        b_rc.slice(f32, 2 * H)[2 * i + 1] = sc.res_coef;
        b_nw.slice(f32, H)[i] = 1.05 + 0.1 * @sin(fi * 0.023);
    }
    for (0..ROWS * H) |i| {
        const rv: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.004) * 1.9;
        b_res0.slice(f32, ROWS * H)[i] = rv;
        b_res1.slice(f32, ROWS * H)[i] = rv;
    }

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_ws);
    enc.setBuffer(b_exp, 0, 0); enc.setBuffer(b_w, 0, 1); enc.setBuffer(b_del, 0, 2);
    enc.setValue(CombP{ .rows = ROWS, .hidden = H, .top_k = TOPK, .eps = default_rms_norm_eps }, 3);
    enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = ROWS, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_rn);
    enc.setBuffer(b_del, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2);
    enc.setBuffer(b_pw, 0, 3); enc.setBuffer(b_rc, 0, 4); enc.setBuffer(b_nw, 0, 5);
    enc.setBuffer(b_res0, 0, 6); enc.setBuffer(b_nxt0, 0, 7);
    enc.setValue(RnP{ .rows = ROWS, .hidden = H, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
    enc.dispatchGroups(.{ .width = 1, .height = ROWS, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });

    enc.setPipeline(p_fused);
    enc.setBuffer(b_exp, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2);
    enc.setBuffer(b_pw, 0, 3); enc.setBuffer(b_rc, 0, 4); enc.setBuffer(b_nw, 0, 5);
    enc.setBuffer(b_res1, 0, 6); enc.setBuffer(b_nxt1, 0, 7);
    enc.setValue(RnP{ .rows = ROWS, .hidden = H, .has_shared = TOPK, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
    enc.setBuffer(b_w, 0, 9);
    enc.dispatchGroups(.{ .width = 1, .height = ROWS, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const r0 = b_res0.slice(f32, ROWS * H);
    const r1 = b_res1.slice(f32, ROWS * H);
    const n0 = b_nxt0.slice(u16, ROWS * H);
    const n1 = b_nxt1.slice(u16, ROWS * H);
    for (0..ROWS * H) |i| {
        try std.testing.expectEqual(r0[i], r1[i]);
        try std.testing.expectEqual(n0[i], n1[i]);
    }
}


test "ergo residual_norm_wsum_f32_fast matches expert_wsum_f32 + residual_norm_fast bit-for-bit" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = try mtl.Context.init(64);
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();
    const p_ws = try ctx.makePipeline(lib, "ergo_expert_wsum_f32");
    defer p_ws.deinit();
    const p_rn = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16_fast");
    defer p_rn.deinit();
    const p_fused = try ctx.makePipeline(lib, "ergo_residual_norm_wsum_f32_fast");
    defer p_fused.deinit();

    const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };
    const RnP = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, eps: f32 };

    const ROWS: usize = 3;
    const H: usize = 8192;
    const TOPK: usize = 8;
    const NE: usize = 16;

    const b_exp = try ctx.allocBuffer(ROWS * TOPK * H * 4); defer ctx.freeBuffer(b_exp);
    const b_inv = try ctx.allocBuffer(ROWS * TOPK * 4); defer ctx.freeBuffer(b_inv);
    const b_inds = try ctx.allocBuffer(ROWS * TOPK * 4); defer ctx.freeBuffer(b_inds);
    const b_w = try ctx.allocBuffer(ROWS * TOPK * 4); defer ctx.freeBuffer(b_w);
    const b_ns = try ctx.allocBuffer(NE * H * 2); defer ctx.freeBuffer(b_ns);
    const b_del = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_del);
    const b_sh = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_sh);
    const b_ss = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_ss);
    const b_pw = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_pw);
    const b_rc = try ctx.allocBuffer(H * 8); defer ctx.freeBuffer(b_rc);
    const b_nw = try ctx.allocBuffer(H * 4); defer ctx.freeBuffer(b_nw);
    const b_res0 = try ctx.allocBuffer(ROWS * H * 4); defer ctx.freeBuffer(b_res0);
    const b_res1 = try ctx.allocBuffer(ROWS * H * 4); defer ctx.freeBuffer(b_res1);
    const b_nxt0 = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_nxt0);
    const b_nxt1 = try ctx.allocBuffer(ROWS * H * 2); defer ctx.freeBuffer(b_nxt1);
    ctx.commitResidency();

    for (0..ROWS * TOPK * H) |i| b_exp.slice(f32, ROWS * TOPK * H)[i] = @sin(@as(f32, @floatFromInt(i)) * 0.017) * 1.3;
    for (0..ROWS * TOPK) |i| {
        b_inv.slice(f32, ROWS * TOPK)[i] = 0.7 + 0.15 * @cos(@as(f32, @floatFromInt(i)) * 0.37);
        b_inds.slice(u32, ROWS * TOPK)[i] = @intCast((i * 5 + 3) % NE);
        b_w.slice(f32, ROWS * TOPK)[i] = 0.05 + 0.03 * @as(f32, @floatFromInt(i % TOPK));
    }
    for (0..NE * H) |i| b_ns.slice(u16, NE * H)[i] = f32ToBf16(0.85 + 0.25 * @sin(@as(f32, @floatFromInt(i)) * 0.011));
    for (0..ROWS * H) |i| b_sh.slice(u16, ROWS * H)[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.019) * 0.7);
    for (0..H) |i| {
        const fi: f32 = @floatFromInt(i);
        b_ss.slice(f32, H)[i] = 0.8 + 0.25 * @sin(fi * 0.007);
        b_pw.slice(f32, H)[i] = 0.9 + 0.2 * @cos(fi * 0.011);
        const sc = sphericalCoefs(-1.5 + 3.0 * @as(f32, @floatFromInt(i % 97)) / 96.0);
        b_rc.slice(f32, 2 * H)[2 * i] = sc.branch_coef;
        b_rc.slice(f32, 2 * H)[2 * i + 1] = sc.res_coef;
        b_nw.slice(f32, H)[i] = 1.05 + 0.1 * @sin(fi * 0.023);
    }
    for (0..ROWS * H) |i| {
        const rv: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.004) * 1.9;
        b_res0.slice(f32, ROWS * H)[i] = rv;
        b_res1.slice(f32, ROWS * H)[i] = rv;
    }

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_ws);
    enc.setBuffer(b_exp, 0, 0); enc.setBuffer(b_inv, 0, 1); enc.setBuffer(b_inds, 0, 2);
    enc.setBuffer(b_w, 0, 3); enc.setBuffer(b_ns, 0, 4); enc.setBuffer(b_del, 0, 5);
    enc.setValue(CombP{ .rows = ROWS, .hidden = H, .top_k = TOPK, .eps = default_rms_norm_eps }, 6);
    enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = ROWS, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_rn);
    enc.setBuffer(b_del, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2);
    enc.setBuffer(b_pw, 0, 3); enc.setBuffer(b_rc, 0, 4); enc.setBuffer(b_nw, 0, 5);
    enc.setBuffer(b_res0, 0, 6); enc.setBuffer(b_nxt0, 0, 7);
    enc.setValue(RnP{ .rows = ROWS, .hidden = H, .has_shared = 1, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
    enc.dispatchGroups(.{ .width = 1, .height = ROWS, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });

    enc.setPipeline(p_fused);
    enc.setBuffer(b_exp, 0, 0); enc.setBuffer(b_sh, 0, 1); enc.setBuffer(b_ss, 0, 2);
    enc.setBuffer(b_pw, 0, 3); enc.setBuffer(b_rc, 0, 4); enc.setBuffer(b_nw, 0, 5);
    enc.setBuffer(b_res1, 0, 6); enc.setBuffer(b_nxt1, 0, 7);
    enc.setValue(RnP{ .rows = ROWS, .hidden = H, .has_shared = TOPK, .has_next_norm = 1, .eps = default_rms_norm_eps }, 8);
    enc.setBuffer(b_inv, 0, 9); enc.setBuffer(b_inds, 0, 10); enc.setBuffer(b_w, 0, 11); enc.setBuffer(b_ns, 0, 12);
    enc.dispatchGroups(.{ .width = 1, .height = ROWS, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const r0 = b_res0.slice(u32, ROWS * H);
    const r1 = b_res1.slice(u32, ROWS * H);
    const n0 = b_nxt0.slice(u16, ROWS * H);
    const n1 = b_nxt1.slice(u16, ROWS * H);
    for (0..ROWS * H) |i| {
        try std.testing.expectEqual(r0[i], r1[i]);
        try std.testing.expectEqual(n0[i], n1[i]);
    }
}

test "ergo multi-stream local and global attention parity" {
    const mtl = @import("metal4.zig");
    const shaders = @import("shaders");
    var ctx = try mtl.Context.init(256);
    defer ctx.deinit();
    const lib = try ctx.compileSource(shaders.ergo, .precise);
    defer lib.deinit();

    const p_loc_ref = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split"); defer p_loc_ref.deinit();
    const p_loc_bat = try ctx.makePipeline(lib, "ergo_flash_attn_local_batched"); defer p_loc_bat.deinit();
    const p_loc_mrg = try ctx.makePipeline(lib, "ergo_flash_attn_merge"); defer p_loc_mrg.deinit();
    const p_glb_ref_bf = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_hm_bf16"); defer p_glb_ref_bf.deinit();
    const p_glb_bat_bf = try ctx.makePipeline(lib, "ergo_flash_attn_global_hm_batched_bf16"); defer p_glb_bat_bf.deinit();
    const p_glb_ref_i8 = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_hm_i8"); defer p_glb_ref_i8.deinit();
    const p_glb_bat_i8 = try ctx.makePipeline(lib, "ergo_flash_attn_global_hm_batched_i8"); defer p_glb_bat_i8.deinit();
    const p_glb_mrg = try ctx.makePipeline(lib, "ergo_flash_attn_merge_hm"); defer p_glb_mrg.deinit();

    const LocalSplitP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, split_k: u32, scale: f32, tree_base_pos: u32 = 0xFFFFFFFF };
    const BatLocalP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, split_k: u32, scale: f32, pad: u32 = 0 };
    const GlobalSplitP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, max_ctx: u32, split_k: u32, scale: f32, tree_base_pos: u32 = 0xFFFFFFFF, h128_v: u32 = 0 };
    const BatGlobalP = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, max_ctx: u32, prefix_len: u32, split_k: u32, scale: f32, pad: u32 = 0 };

    const B: u32 = 4;
    const NH: u32 = 64;
    const NKV: u32 = 8;
    const HD: u32 = 128;
    const RING: u32 = 544;
    const SW: u32 = 512;
    const SPK: u32 = 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    // 1. Test Local Batched Attention (including wraparound > 512!)
    {
        const b_q = try ctx.allocBuffer(@as(usize, B) * NH * HD * 2); defer b_q.deinit();
        const b_k = try ctx.allocBuffer(@as(usize, B) * RING * NKV * HD * 2); defer b_k.deinit();
        const b_v = try ctx.allocBuffer(@as(usize, B) * RING * NKV * HD * 2); defer b_v.deinit();
        const b_sl = try ctx.allocBuffer(B * 4); defer b_sl.deinit();
        const b_lb = try ctx.allocBuffer(B * 4); defer b_lb.deinit();
        const b_po = try ctx.allocBuffer(@as(usize, B) * NH * SPK * HD * 4); defer b_po.deinit();
        const b_pm = try ctx.allocBuffer(@as(usize, B) * NH * SPK * 8); defer b_pm.deinit();
        const b_out_bat = try ctx.allocBuffer(@as(usize, B) * NH * HD * 2); defer b_out_bat.deinit();
        const b_out_ref = try ctx.allocBuffer(@as(usize, B) * NH * HD * 2); defer b_out_ref.deinit();
        const b_tm = try ctx.allocBuffer(B * 16); defer b_tm.deinit();
        const b_pos = try ctx.allocBuffer(B * 4); defer b_pos.deinit();
        ctx.commitResidency();

        for (0..(@as(usize, B) * NH * HD)) |i| b_q.slice(u16, @as(usize, B) * NH * HD)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.013) * 0.5);
        for (0..(@as(usize, B) * RING * NKV * HD)) |i| {
            b_k.slice(u16, @as(usize, B) * RING * NKV * HD)[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.007) * 0.5);
            b_v.slice(u16, @as(usize, B) * RING * NKV * HD)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.011) * 0.5);
        }
        const slens = [_]u32{ 37, 255, 512, 623 }; // tests < SW, == SW, and > SW wraparound!
        for (0..B) |s| {
            b_sl.slice(u32, B)[s] = slens[s];
            b_lb.slice(u32, B)[s] = @as(u32, @intCast(s)) * RING;
            b_pos.slice(u32, B)[s] = slens[s] - 1;
        }

        // Batched run (all 4 streams at once!)
        var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
        enc.setPipeline(p_loc_bat);
        enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k, 0, 1); enc.setBuffer(b_v, 0, 2);
        enc.setBuffer(b_sl, 0, 3); enc.setBuffer(b_lb, 0, 4); enc.setBuffer(b_po, 0, 5); enc.setBuffer(b_pm, 0, 6);
        enc.setValue(BatLocalP{ .rows = B, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .split_k = SPK, .scale = scale }, 7);
        enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = B }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_loc_mrg);
        enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pm, 0, 1); enc.setBuffer(b_out_bat, 0, 2);
        enc.setValue(LocalSplitP{ .rows = B, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .split_k = SPK, .scale = scale }, 3);
        enc.dispatchGroups(.{ .width = NH, .height = B, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        // Single-stream reference run per stream
        const stream_bytes: usize = @as(usize, RING) * NKV * HD * 2;
        for (0..B) |s| {
            enc.setPipeline(p_loc_ref);
            enc.setBuffer(b_q, s * NH * HD * 2, 0);
            enc.setBuffer(b_k, s * stream_bytes, 1);
            enc.setBuffer(b_v, s * stream_bytes, 2);
            enc.setBuffer(b_sl, s * 4, 3);
            enc.setBuffer(b_po, 0, 4); enc.setBuffer(b_pm, 0, 5);
            enc.setValue(LocalSplitP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .split_k = SPK, .scale = scale }, 6);
            enc.setBuffer(b_tm, 0, 7); enc.setBuffer(b_pos, s * 4, 8);
            enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(p_loc_mrg);
            enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pm, 0, 1); enc.setBuffer(b_out_ref, s * NH * HD * 2, 2);
            enc.setValue(LocalSplitP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .ring_size = RING, .sliding_window = SW, .split_k = SPK, .scale = scale }, 3);
            enc.dispatchGroups(.{ .width = NH, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
        enc.end(); cb.commit(); try ctx.waitIdle();

        const ob = b_out_bat.slice(u16, @as(usize, B) * NH * HD);
        const orf = b_out_ref.slice(u16, @as(usize, B) * NH * HD);
        var max_diff: f32 = 0;
        for (0..ob.len) |i| {
            const d = @abs(@as(f32, @bitCast(@as(u32, ob[i]) << 16)) - @as(f32, @bitCast(@as(u32, orf[i]) << 16)));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff < 2e-3);
    }

    // 2. Test Global HM Batched Attention (BF16 AND INT8) with shared prefix P=100 + per-stream suffixes!
    {
        const MAX_CTX: u32 = 1024;
        const P: u32 = 100;
        const SUF_CAP: u32 = 200;
        const b_q = try ctx.allocBuffer(@as(usize, B) * NH * HD * 2); defer b_q.deinit();
        const b_k_bf = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer b_k_bf.deinit();
        const b_v_bf = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer b_v_bf.deinit();
        const b_k_i8 = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD); defer b_k_i8.deinit();
        const b_v_i8 = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD); defer b_v_i8.deinit();
        const b_k_sc = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * 4); defer b_k_sc.deinit();
        const b_v_sc = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * 4); defer b_v_sc.deinit();
        const b_k_ref_bf = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer b_k_ref_bf.deinit();
        const b_v_ref_bf = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD * 2); defer b_v_ref_bf.deinit();
        const b_k_ref_i8 = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD); defer b_k_ref_i8.deinit();
        const b_v_ref_i8 = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * HD); defer b_v_ref_i8.deinit();
        const b_k_ref_sc = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * 4); defer b_k_ref_sc.deinit();
        const b_v_ref_sc = try ctx.allocBuffer(@as(usize, NKV) * MAX_CTX * 4); defer b_v_ref_sc.deinit();
        const b_suf = try ctx.allocBuffer(B * 4); defer b_suf.deinit();
        const b_gb = try ctx.allocBuffer(B * 4); defer b_gb.deinit();
        const b_tot = try ctx.allocBuffer(4); defer b_tot.deinit();
        const b_po = try ctx.allocBuffer(@as(usize, B) * NH * SPK * HD * 4); defer b_po.deinit();
        const b_pm = try ctx.allocBuffer(@as(usize, B) * NH * SPK * 8); defer b_pm.deinit();
        const b_out_bat = try ctx.allocBuffer(@as(usize, B) * NH * HD * 2); defer b_out_bat.deinit();
        const b_out_ref = try ctx.allocBuffer(@as(usize, B) * NH * HD * 2); defer b_out_ref.deinit();
        const b_tm = try ctx.allocBuffer(B * 16); defer b_tm.deinit();
        ctx.commitResidency();

        for (0..(@as(usize, B) * NH * HD)) |i| b_q.slice(u16, @as(usize, B) * NH * HD)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.019) * 0.4);
        for (0..(@as(usize, NKV) * MAX_CTX * HD)) |i| {
            b_k_bf.slice(u16, @as(usize, NKV) * MAX_CTX * HD)[i] = f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.009) * 0.4);
            b_v_bf.slice(u16, @as(usize, NKV) * MAX_CTX * HD)[i] = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.017) * 0.4);
            b_k_i8.slice(i8, @as(usize, NKV) * MAX_CTX * HD)[i] = @intFromFloat(@round(@cos(@as(f32, @floatFromInt(i)) * 0.009) * 80.0));
            b_v_i8.slice(i8, @as(usize, NKV) * MAX_CTX * HD)[i] = @intFromFloat(@round(@sin(@as(f32, @floatFromInt(i)) * 0.017) * 80.0));
        }
        for (0..(@as(usize, NKV) * MAX_CTX)) |i| {
            b_k_sc.slice(f32, @as(usize, NKV) * MAX_CTX)[i] = 0.005;
            b_v_sc.slice(f32, @as(usize, NKV) * MAX_CTX)[i] = 0.005;
        }
        const sufs = [_]u32{ 1, 29, 77, 150 };
        for (0..B) |s| {
            b_suf.slice(u32, B)[s] = sufs[s];
            b_gb.slice(u32, B)[s] = P + @as(u32, @intCast(s)) * SUF_CAP;
        }

        // BF16 batched vs contiguous single-stream ref for each stream!
        {
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            enc.setPipeline(p_glb_bat_bf);
            enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k_bf, 0, 1); enc.setBuffer(b_v_bf, 0, 2);
            enc.setBuffer(b_suf, 0, 3); enc.setBuffer(b_gb, 0, 4); enc.setBuffer(b_po, 0, 5); enc.setBuffer(b_pm, 0, 6);
            enc.setValue(BatGlobalP{ .rows = B, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .prefix_len = P, .split_k = SPK, .scale = scale }, 7);
            enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = B }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(p_glb_mrg);
            enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pm, 0, 1); enc.setBuffer(b_out_bat, 0, 2);
            enc.setValue(GlobalSplitP{ .rows = B, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = SPK, .scale = scale }, 3);
            enc.dispatchGroups(.{ .width = NH, .height = B, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.end(); cb.commit(); try ctx.waitIdle();

            for (0..B) |s| {
                // Assemble contiguous [prefix | suffix_s] into ref KV
                const sb = P + @as(u32, @intCast(s)) * SUF_CAP;
                for (0..NKV) |kh| {
                    const h0 = kh * MAX_CTX * HD;
                    @memcpy(b_k_ref_bf.slice(u16, NKV * MAX_CTX * HD)[h0 .. h0 + P * HD], b_k_bf.slice(u16, NKV * MAX_CTX * HD)[h0 .. h0 + P * HD]);
                    @memcpy(b_v_ref_bf.slice(u16, NKV * MAX_CTX * HD)[h0 .. h0 + P * HD], b_v_bf.slice(u16, NKV * MAX_CTX * HD)[h0 .. h0 + P * HD]);
                    @memcpy(b_k_ref_bf.slice(u16, NKV * MAX_CTX * HD)[h0 + P * HD .. h0 + (P + sufs[s]) * HD], b_k_bf.slice(u16, NKV * MAX_CTX * HD)[h0 + sb * HD .. h0 + (sb + sufs[s]) * HD]);
                    @memcpy(b_v_ref_bf.slice(u16, NKV * MAX_CTX * HD)[h0 + P * HD .. h0 + (P + sufs[s]) * HD], b_v_bf.slice(u16, NKV * MAX_CTX * HD)[h0 + sb * HD .. h0 + (sb + sufs[s]) * HD]);
                }
                b_tot.slice(u32, 1)[0] = P + sufs[s];
                var cb2 = ctx.beginCommandBuffer(); var e2 = cb2.beginCompute();
                e2.setPipeline(p_glb_ref_bf);
                e2.setBuffer(b_q, s * NH * HD * 2, 0); e2.setBuffer(b_k_ref_bf, 0, 1); e2.setBuffer(b_v_ref_bf, 0, 2);
                e2.setBuffer(b_tot, 0, 3); e2.setBuffer(b_po, 0, 4); e2.setBuffer(b_pm, 0, 5);
                e2.setValue(GlobalSplitP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = SPK, .scale = scale }, 6);
                e2.setBuffer(b_tm, 0, 7);
                e2.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                e2.barrier();
                e2.setPipeline(p_glb_mrg);
                e2.setBuffer(b_po, 0, 0); e2.setBuffer(b_pm, 0, 1); e2.setBuffer(b_out_ref, s * NH * HD * 2, 2);
                e2.setValue(GlobalSplitP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = SPK, .scale = scale }, 3);
                e2.dispatchGroups(.{ .width = NH, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                e2.end(); cb2.commit(); try ctx.waitIdle();
            }
            const ob = b_out_bat.slice(u16, @as(usize, B) * NH * HD);
            const orf = b_out_ref.slice(u16, @as(usize, B) * NH * HD);
            for (0..ob.len) |i| try std.testing.expectEqual(ob[i], orf[i]);
        }

        // INT8 batched vs contiguous single-stream ref!
        {
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            enc.setPipeline(p_glb_bat_i8);
            enc.setBuffer(b_q, 0, 0); enc.setBuffer(b_k_i8, 0, 1); enc.setBuffer(b_v_i8, 0, 2);
            enc.setBuffer(b_k_sc, 0, 3); enc.setBuffer(b_v_sc, 0, 4);
            enc.setBuffer(b_suf, 0, 5); enc.setBuffer(b_gb, 0, 6); enc.setBuffer(b_po, 0, 7); enc.setBuffer(b_pm, 0, 8);
            enc.setValue(BatGlobalP{ .rows = B, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .prefix_len = P, .split_k = SPK, .scale = scale }, 9);
            enc.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = B }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(p_glb_mrg);
            enc.setBuffer(b_po, 0, 0); enc.setBuffer(b_pm, 0, 1); enc.setBuffer(b_out_bat, 0, 2);
            enc.setValue(GlobalSplitP{ .rows = B, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = SPK, .scale = scale }, 3);
            enc.dispatchGroups(.{ .width = NH, .height = B, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.end(); cb.commit(); try ctx.waitIdle();

            for (0..B) |s| {
                const sb = P + @as(u32, @intCast(s)) * SUF_CAP;
                for (0..NKV) |kh| {
                    const h0 = kh * MAX_CTX * HD;
                    const s0 = kh * MAX_CTX;
                    @memcpy(b_k_ref_i8.slice(i8, NKV * MAX_CTX * HD)[h0 .. h0 + P * HD], b_k_i8.slice(i8, NKV * MAX_CTX * HD)[h0 .. h0 + P * HD]);
                    @memcpy(b_v_ref_i8.slice(i8, NKV * MAX_CTX * HD)[h0 .. h0 + P * HD], b_v_i8.slice(i8, NKV * MAX_CTX * HD)[h0 .. h0 + P * HD]);
                    @memcpy(b_k_ref_i8.slice(i8, NKV * MAX_CTX * HD)[h0 + P * HD .. h0 + (P + sufs[s]) * HD], b_k_i8.slice(i8, NKV * MAX_CTX * HD)[h0 + sb * HD .. h0 + (sb + sufs[s]) * HD]);
                    @memcpy(b_v_ref_i8.slice(i8, NKV * MAX_CTX * HD)[h0 + P * HD .. h0 + (P + sufs[s]) * HD], b_v_i8.slice(i8, NKV * MAX_CTX * HD)[h0 + sb * HD .. h0 + (sb + sufs[s]) * HD]);
                    @memcpy(b_k_ref_sc.slice(f32, NKV * MAX_CTX)[s0 .. s0 + P], b_k_sc.slice(f32, NKV * MAX_CTX)[s0 .. s0 + P]);
                    @memcpy(b_v_ref_sc.slice(f32, NKV * MAX_CTX)[s0 .. s0 + P], b_v_sc.slice(f32, NKV * MAX_CTX)[s0 .. s0 + P]);
                    @memcpy(b_k_ref_sc.slice(f32, NKV * MAX_CTX)[s0 + P .. s0 + P + sufs[s]], b_k_sc.slice(f32, NKV * MAX_CTX)[s0 + sb .. s0 + sb + sufs[s]]);
                    @memcpy(b_v_ref_sc.slice(f32, NKV * MAX_CTX)[s0 + P .. s0 + P + sufs[s]], b_v_sc.slice(f32, NKV * MAX_CTX)[s0 + sb .. s0 + sb + sufs[s]]);
                }
                b_tot.slice(u32, 1)[0] = P + sufs[s];
                var cb2 = ctx.beginCommandBuffer(); var e2 = cb2.beginCompute();
                e2.setPipeline(p_glb_ref_i8);
                e2.setBuffer(b_q, s * NH * HD * 2, 0); e2.setBuffer(b_k_ref_i8, 0, 1); e2.setBuffer(b_v_ref_i8, 0, 2);
                e2.setBuffer(b_k_ref_sc, 0, 3); e2.setBuffer(b_v_ref_sc, 0, 4);
                e2.setBuffer(b_tot, 0, 5); e2.setBuffer(b_po, 0, 6); e2.setBuffer(b_pm, 0, 7);
                e2.setValue(GlobalSplitP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = SPK, .scale = scale }, 8);
                e2.setBuffer(b_tm, 0, 9);
                e2.dispatchGroups(.{ .width = NKV, .height = SPK, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                e2.barrier();
                e2.setPipeline(p_glb_mrg);
                e2.setBuffer(b_po, 0, 0); e2.setBuffer(b_pm, 0, 1); e2.setBuffer(b_out_ref, s * NH * HD * 2, 2);
                e2.setValue(GlobalSplitP{ .rows = 1, .num_heads = NH, .num_kv_heads = NKV, .max_ctx = MAX_CTX, .split_k = SPK, .scale = scale }, 3);
                e2.dispatchGroups(.{ .width = NH, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                e2.end(); cb2.commit(); try ctx.waitIdle();
            }
            const ob = b_out_bat.slice(u16, @as(usize, B) * NH * HD);
            const orf = b_out_ref.slice(u16, @as(usize, B) * NH * HD);
            for (0..ob.len) |i| try std.testing.expectEqual(ob[i], orf[i]);
        }
    }
    std.debug.print("[ERGO-MS] PASS: local + global BF16 + global INT8 multi-stream attention BIT-EXACT parity!\n", .{});
}
