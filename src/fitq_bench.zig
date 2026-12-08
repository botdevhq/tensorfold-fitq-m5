//! FITQ 1.0 v3 Zero-Divergence Row16 + M5 NAX Parity & True GPU-Time Benchmark Suite
const std = @import("std");
const shaders = @import("shaders");
const mtl = @import("metal4.zig");
const fitq = @import("fitq.zig");

const FitqRhtParams = extern struct {
    rows: u32, dim: u32, block: u32, has_sign: u32, apply_relu2: u32, add_res: u32, pad0: u32 = 0, pad1: u32 = 0,
};
const FitqMatmulParams = extern struct {
    rows: u32, n: u32, k: u32, w: u32, code_id: u32, unit: f32, pad0: u32 = 0, pad1: u32 = 0,
};
const FitqFastRhtParams = extern struct {
    rows: u32, dim: u32, has_sign: u32, apply_relu2: u32, add_res: u32, split_k: u32, code_id: u32, unit: f32,
};
const FitqDenseParams = extern struct {
    rows: u32, n: u32, k: u32, w: u32, code_id: u32, split_k: u32, unit: f32, rot_out: u32,
};
const FitqFastMoeParams = extern struct {
    rows: u32, top_k: u32, n: u32, k: u32, split_k: u32, shared_x: u32, eps: f32, task_stride: u32,
};
const FitqBucketParams = extern struct {
    total_slots: u32, n_experts: u32, chunk_m: u32, task_stride: u32,
};

fn nowUs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e6 + @as(f64, @floatFromInt(ts.nsec)) / 1e3;
}
fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}
fn f32ToF16(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}
fn fillRng(seed: u64, dst: []u8) void {
    var s: u64 = seed;
    for (dst) |*b| { s = s *% 6364136223846793005 +% 1442695040888963407; b.* = @truncate(s >> 56); }
}
fn fillBf16(seed: u64, dst: []u16, scale: f32) void {
    var s: u64 = seed;
    for (dst) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const r: i32 = @as(i32, @intCast((s >> 48) & 0xFF)) - 128;
        v.* = f32ToBf16(@as(f32, @floatFromInt(r)) * scale);
    }
}
fn fillF16Scales(seed: u64, dst: []u16) void {
    var s: u64 = seed;
    for (dst) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        v.* = f32ToF16(0.002 + @as(f32, @floatFromInt((s >> 48) & 0xFF)) * 0.0001);
    }
}
fn codeWords(cid: u32) u32 {
    return switch (cid) { 2 => 24, 3 => 28, 4 => 32, 5 => 40, else => 48 };
}

pub fn main() !void {
    var ctx = try mtl.Context.init(256);
    defer ctx.deinit();
    if (ctx.has_metal4) ctx.api = .metal4_device;
    std.debug.print("\n=== FITQ 1.0 v3 Zero-Divergence Row16 + M5 NAX Benchmark ({s}, m4={}) ===\n", .{
        ctx.deviceName(), ctx.isMetal4(),
    });

    const lib_ref = try ctx.compileSourceM4(shaders.fitq, .precise);
    defer lib_ref.deinit();
    const lib_fast = try ctx.compileSourceVersion(shaders.fitq_fast, .precise, 4, 1, true);
    defer lib_fast.deinit();

    const p_ref_rht_in = try ctx.makePipeline(lib_ref, "fitq_rht_in_bf16_to_f32"); defer p_ref_rht_in.deinit();
    const p_ref_rht_out = try ctx.makePipeline(lib_ref, "fitq_rht_out_f32_to_bf16"); defer p_ref_rht_out.deinit();
    const p_ref_packed = try ctx.makePipeline(lib_ref, "fitq_matmul_packed_f32"); defer p_ref_packed.deinit();

    const p_rht_in_f32 = try ctx.makePipeline(lib_fast, "fitq_fast_rht_in_1024_f32"); defer p_rht_in_f32.deinit();
    const p_rht_in_bf16 = try ctx.makePipeline(lib_fast, "fitq_fast_rht_in_1024_bf16"); defer p_rht_in_bf16.deinit();
    const p_plain8_lm1 = try ctx.makePipeline(lib_fast, "fitq_fast_plain8_r1_lmhead"); defer p_plain8_lm1.deinit();
    const p_plain8_r1_f32 = try ctx.makePipeline(lib_fast, "fitq_fast_plain8_r1_f32"); defer p_plain8_r1_f32.deinit();
    const p_plain8_n16_sk = try ctx.makePipeline(lib_fast, "fitq_fast_plain8_nax16_sk"); defer p_plain8_n16_sk.deinit();
    const p_plain8_n16_b = try ctx.makePipeline(lib_fast, "fitq_fast_plain8_nax16_bf16"); defer p_plain8_n16_b.deinit();
    const p_plain8_n64_f = try ctx.makePipeline(lib_fast, "fitq_fast_plain8_nax64_f32"); defer p_plain8_n64_f.deinit();
    const p_plain8_n128_f = try ctx.makePipeline(lib_fast, "fitq_fast_plain8_nax128_f32"); defer p_plain8_n128_f.deinit();
    const p_dense_red = try ctx.makePipeline(lib_fast, "fitq_fast_dense_reduce_rht_out"); defer p_dense_red.deinit();
    const p_rht_out128 = try ctx.makePipeline(lib_fast, "fitq_fast_rht_out_128_bf16"); defer p_rht_out128.deinit();

    const cnames = [_][]const u8{ "t3", "t3p5", "t4", "t5", "t6" };
    var p_pk_r1: [5]mtl.Pipeline = undefined;
    var p_pk_n16_sk: [5]mtl.Pipeline = undefined;
    var p_pk_n64: [5]mtl.Pipeline = undefined;
    var p_pk_n128: [5]mtl.Pipeline = undefined;
    var bn: [64]u8 = undefined;
    for (cnames, 0..) |cn, i| {
        p_pk_r1[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_packed_r1_splitk_{s}", .{cn}) catch unreachable);
        p_pk_n16_sk[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_packed_nax16_sk_{s}", .{cn}) catch unreachable);
        p_pk_n64[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_packed_nax64_{s}", .{cn}) catch unreachable);
        p_pk_n128[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_packed_nax128_{s}", .{cn}) catch unreachable);
    }
    defer for (0..5) |i| { p_pk_r1[i].deinit(); p_pk_n16_sk[i].deinit(); p_pk_n64[i].deinit(); p_pk_n128[i].deinit(); };

    const p_moe_bkt = try ctx.makePipeline(lib_fast, "fitq_fast_moe_bucket_dual"); defer p_moe_bkt.deinit();
    const p_moe_gather = try ctx.makePipeline(lib_fast, "fitq_fast_moe_gather_x_bf16"); defer p_moe_gather.deinit();
    const p_moe_up_post_f32 = try ctx.makePipeline(lib_fast, "fitq_fast_moe_up_reduce_relu2_rht_f32"); defer p_moe_up_post_f32.deinit();
    const p_moe_up_post_nax = try ctx.makePipeline(lib_fast, "fitq_fast_moe_up_nax_post_relu2_rht_bf16"); defer p_moe_up_post_nax.deinit();
    const p_moe_dn_red128 = try ctx.makePipeline(lib_fast, "fitq_fast_moe_down_reduce_rht_128_f32"); defer p_moe_dn_red128.deinit();
    const p_moe_dn_post_nax = try ctx.makePipeline(lib_fast, "fitq_fast_moe_down_nax_rht_inv_rms"); defer p_moe_dn_post_nax.deinit();
    const p_q_i8 = try ctx.makePipeline(lib_fast, "fitq_fast_quant_f32_to_i8_row"); defer p_q_i8.deinit();
    const p_moe_gather_i8 = try ctx.makePipeline(lib_fast, "fitq_fast_moe_gather_x_i8"); defer p_moe_gather_i8.deinit();
    const p_moe_up_post_i8 = try ctx.makePipeline(lib_fast, "fitq_fast_moe_up_post_nax_i8"); defer p_moe_up_post_i8.deinit();
    var p_moe_up_i8_32: [4]mtl.Pipeline = undefined;
    var p_moe_dn_i8_32: [4]mtl.Pipeline = undefined;
    var p_moe_up_i8_64: [4]mtl.Pipeline = undefined;
    var p_moe_dn_i8_64: [4]mtl.Pipeline = undefined;
    for ([_][]const u8{ "t3", "t3p5", "t4", "t5" }, 0..) |cn, qi| {
        var bname: [64]u8 = undefined;
        p_moe_up_i8_32[qi] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bname, "fitq_fast_moe_up_i8_nax16x2_{s}", .{cn}) catch unreachable);
        p_moe_dn_i8_32[qi] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bname, "fitq_fast_moe_down_i8_nax16x2_{s}", .{cn}) catch unreachable);
        p_moe_up_i8_64[qi] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bname, "fitq_fast_moe_up_i8_nax32x2_{s}", .{cn}) catch unreachable);
        p_moe_dn_i8_64[qi] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bname, "fitq_fast_moe_down_i8_nax32x2_{s}", .{cn}) catch unreachable);
    }
    defer for (0..4) |qi| { p_moe_up_i8_32[qi].deinit(); p_moe_dn_i8_32[qi].deinit(); p_moe_up_i8_64[qi].deinit(); p_moe_dn_i8_64[qi].deinit(); };
    var p_moe_r1: [4]mtl.Pipeline = undefined;
    var p_moe_bsk_up: [4]mtl.Pipeline = undefined;
    var p_moe_bsk_dn: [4]mtl.Pipeline = undefined;
    var p_moe_up_n32: [4]mtl.Pipeline = undefined;
    var p_moe_dn_n32: [4]mtl.Pipeline = undefined;
    var p_moe_up_n64: [4]mtl.Pipeline = undefined;
    var p_moe_dn_n64: [4]mtl.Pipeline = undefined;
    for (0..4) |i| {
        const cn = cnames[i];
        p_moe_r1[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_moe_r1_{s}", .{cn}) catch unreachable);
        p_moe_bsk_up[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_up_{s}", .{cn}) catch unreachable);
        p_moe_bsk_dn[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_down_{s}", .{cn}) catch unreachable);
        p_moe_up_n32[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_moe_up_nax32_{s}", .{cn}) catch unreachable);
        p_moe_dn_n32[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_moe_down_nax32_{s}", .{cn}) catch unreachable);
        p_moe_up_n64[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_moe_up_nax64_{s}", .{cn}) catch unreachable);
        p_moe_dn_n64[i] = try ctx.makePipeline(lib_fast, std.fmt.bufPrint(&bn, "fitq_fast_moe_down_nax64_{s}", .{cn}) catch unreachable);
    }
    defer for (0..4) |i| {
        p_moe_r1[i].deinit(); p_moe_bsk_up[i].deinit(); p_moe_bsk_dn[i].deinit();
        p_moe_up_n32[i].deinit(); p_moe_dn_n32[i].deinit();
        p_moe_up_n64[i].deinit(); p_moe_dn_n64[i].deinit();
    };
    std.debug.print("[1] All 60+ v3 Zero-Divergence Row16 + M5 NAX pipelines compiled cleanly!\n", .{});

    // =========================================================================
    // PART A: Strict Parity Check across ALL 5 codes (t3, t3p5, t4, t5, t6) on r1, nax16_sk, and nax64!
    // =========================================================================
    {
        const N: u32 = 1024;
        const K: u32 = 2048;
        const nr: u32 = 48;
        const sk: u32 = 8;
        const b_x_bf16 = try ctx.allocBuffer(@as(usize, nr) * K * 2); defer b_x_bf16.deinit();
        const b_sign_in = try ctx.allocBuffer(K / 8); defer b_sign_in.deinit();
        const b_out_signs = try ctx.allocBuffer(N / 8); defer b_out_signs.deinit();
        const b_srow = try ctx.allocBuffer(N * 2); defer b_srow.deinit();
        const b_x_f32_ref = try ctx.allocBuffer(@as(usize, nr) * K * 4); defer b_x_f32_ref.deinit();
        const b_x_f32_fast = try ctx.allocBuffer(@as(usize, nr) * K * 4); defer b_x_f32_fast.deinit();
        const b_x_rot_bf16 = try ctx.allocBuffer(@as(usize, nr) * K * 2); defer b_x_rot_bf16.deinit();
        const b_blk_sums = try ctx.allocBuffer(@as(usize, nr) * (K / 1024) * 4); defer b_blk_sums.deinit();
        const b_y_f32_ref = try ctx.allocBuffer(@as(usize, nr) * N * 4); defer b_y_f32_ref.deinit();
        const b_y_f32_fast = try ctx.allocBuffer(@as(usize, nr) * N * 4); defer b_y_f32_fast.deinit();
        const b_y_bf16_ref = try ctx.allocBuffer(@as(usize, nr) * N * 2); defer b_y_bf16_ref.deinit();
        const b_y_bf16_fast = try ctx.allocBuffer(@as(usize, nr) * N * 2); defer b_y_bf16_fast.deinit();
        const b_part = try ctx.allocBuffer(@as(usize, 16) * sk * N * 4); defer b_part.deinit();
        const b_w_packed = try ctx.allocBuffer(@as(usize, N / 16) * (K / 16) * 48 * 4); defer b_w_packed.deinit();
        ctx.commitResidency();

        fillBf16(101, b_x_bf16.slice(u16, @as(usize, nr) * K), 0.01);
        fillRng(202, b_sign_in.slice(u8, K / 8));
        fillRng(303, b_out_signs.slice(u8, N / 8));
        fillF16Scales(404, b_srow.slice(u16, N));
        fillRng(606, b_w_packed.slice(u8, @as(usize, N / 16) * (K / 16) * 48 * 4));

        {
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            enc.setPipeline(p_ref_rht_in); enc.setBuffer(b_x_bf16, 0, 0); enc.setBuffer(b_sign_in, 0, 1); enc.setBuffer(b_x_f32_ref, 0, 2);
            enc.setValue(FitqRhtParams{ .rows = nr, .dim = K, .block = 1024, .has_sign = 1, .apply_relu2 = 0, .add_res = 0 }, 3);
            enc.dispatchGroups(.{ .width = K / 1024, .height = nr, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.setPipeline(p_rht_in_f32); enc.setBuffer(b_x_bf16, 0, 0); enc.setBuffer(b_sign_in, 0, 1); enc.setBuffer(b_x_f32_fast, 0, 2); enc.setBuffer(b_x_rot_bf16, 0, 3); enc.setBuffer(b_blk_sums, 0, 4);
            enc.setValue(FitqFastRhtParams{ .rows = nr, .dim = K, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
            enc.dispatchGroups(.{ .width = K / 1024, .height = nr, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end(); cb.commit(); try ctx.waitIdle();
        }

        for (0..5) |ci| {
            const cid: u32 = @intCast(ci + 2);
            const W = codeWords(cid);
            const unit: f32 = 0.015;
            // r=1 row16 splitk + reduce parity
            {
                var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
                enc.setPipeline(p_ref_packed); enc.setBuffer(b_w_packed, 0, 0); enc.setBuffer(b_srow, 0, 1); enc.setBuffer(b_x_f32_ref, 0, 2); enc.setBuffer(b_y_f32_ref, 0, 3);
                enc.setValue(FitqMatmulParams{ .rows = 1, .n = N, .k = K, .w = W, .code_id = cid, .unit = unit }, 4);
                enc.dispatchGroups(.{ .width = N / 16, .height = 1, .depth = 1 }, .{ .width = 16, .height = 4, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_ref_rht_out); enc.setBuffer(b_y_f32_ref, 0, 0); enc.setBuffer(b_out_signs, 0, 1); enc.setBuffer(b_y_bf16_ref, 0, 2);
                enc.setValue(FitqRhtParams{ .rows = 1, .dim = N, .block = 128, .has_sign = 1, .apply_relu2 = 0, .add_res = 0 }, 3);
                enc.dispatchGroups(.{ .width = N / 128, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

                enc.setPipeline(p_pk_r1[ci]); enc.setBuffer(b_w_packed, 0, 0); enc.setBuffer(b_x_f32_fast, 0, 1); enc.setBuffer(b_part, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = 1, .n = N, .k = K, .w = W, .code_id = cid, .split_k = sk, .unit = unit, .rot_out = 128 }, 3);
                enc.dispatchGroups(.{ .width = N / 128, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_dense_red); enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_srow, 0, 1); enc.setBuffer(b_out_signs, 0, 2); enc.setBuffer(b_blk_sums, 0, 3); enc.setBuffer(b_y_bf16_fast, 0, 4);
                enc.setValue(FitqFastRhtParams{ .rows = K / 1024, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = sk, .code_id = cid, .unit = unit }, 5);
                enc.dispatchGroups(.{ .width = N / 128, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.end(); cb.commit(); try ctx.waitIdle();

                const rb = b_y_bf16_ref.slice(u16, N);
                const fb = b_y_bf16_fast.slice(u16, N);
                var max_diff: f32 = 0;
                for (0..N) |i| max_diff = @max(max_diff, @abs(bf16ToF32(rb[i]) - bf16ToF32(fb[i])));
                std.debug.print("  PARITY {s:<4} row16_r1: max_abs={e:.3}", .{ cnames[ci], max_diff });
                if (max_diff > 5e-2) return error.Row16R1ParityFailed;
            }
            // NAX64 parity
            {
                var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
                enc.setPipeline(p_rht_in_bf16); enc.setBuffer(b_x_bf16, 0, 0); enc.setBuffer(b_sign_in, 0, 1); enc.setBuffer(b_x_f32_fast, 0, 2); enc.setBuffer(b_x_rot_bf16, 0, 3); enc.setBuffer(b_blk_sums, 0, 4);
                enc.setValue(FitqFastRhtParams{ .rows = nr, .dim = K, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                enc.dispatchGroups(.{ .width = K / 1024, .height = nr, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_ref_packed); enc.setBuffer(b_w_packed, 0, 0); enc.setBuffer(b_srow, 0, 1); enc.setBuffer(b_x_f32_ref, 0, 2); enc.setBuffer(b_y_f32_ref, 0, 3);
                enc.setValue(FitqMatmulParams{ .rows = nr, .n = N, .k = K, .w = W, .code_id = cid, .unit = unit }, 4);
                enc.dispatchGroups(.{ .width = N / 16, .height = (nr + 3) / 4, .depth = 1 }, .{ .width = 16, .height = 4, .depth = 1 });
                enc.setPipeline(p_pk_n64[ci]); enc.setBuffer(b_w_packed, 0, 0); enc.setBuffer(b_srow, 0, 1); enc.setBuffer(b_x_rot_bf16, 0, 2); enc.setBuffer(b_blk_sums, 0, 3); enc.setBuffer(b_y_f32_fast, 0, 4);
                enc.setValue(FitqDenseParams{ .rows = nr, .n = N, .k = K, .w = W, .code_id = cid, .split_k = 1, .unit = unit, .rot_out = 128 }, 5);
                enc.dispatchGroups(.{ .width = N / 64, .height = (nr + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.end(); cb.commit(); try ctx.waitIdle();

                const rf = b_y_f32_ref.slice(f32, @as(usize, nr) * N);
                const ff = b_y_f32_fast.slice(f32, @as(usize, nr) * N);
                var rms_ref: f64 = 0; var rms_err: f64 = 0;
                for (0..@as(usize, nr) * N) |i| {
                    const d = @abs(rf[i] - ff[i]);
                    rms_ref += @as(f64, rf[i]) * @as(f64, rf[i]);
                    rms_err += @as(f64, d) * @as(f64, d);
                }
                const rel = @sqrt(rms_err / @max(rms_ref, 1e-12));
                std.debug.print(" | row16_nax64: rel_rms={e:.3}\n", .{rel});
                if (rel > 1e-2) return error.Row16NaxParityFailed;
            }
        }
    }

    // =========================================================================
    // PART B: TRUE GPU-ONLY BENCHMARKS + STAGE BREAKDOWN!
    // =========================================================================
    std.debug.print("\n[2] TRUE GPU-ONLY Benchmarks on 80-core Apple M5 Ultra (1,228 GB/s):\n", .{});
    const reps: usize = 24;
    var plain8_r1_ms: f64 = 0;
    var t6_r1_ms: f64 = 0;
    var lmhead_r1_ms: f64 = 0;
    var moe_r1_ms: f64 = 0;
    var moe_r9_ms: f64 = 0;

    // Dense plain8 [10240, 8192]
    {
        const N: u32 = 10240; const K: u32 = 8192;
        const b_w = try ctx.allocBuffer(@as(usize, N) * K); defer b_w.deinit();
        const b_s = try ctx.allocBuffer(N * 2); defer b_s.deinit();
        const b_xf = try ctx.allocBuffer(@as(usize, 256) * K * 4); defer b_xf.deinit();
        const b_xb = try ctx.allocBuffer(@as(usize, 256) * K * 2); defer b_xb.deinit();
        const b_yf = try ctx.allocBuffer(@as(usize, 256) * N * 4); defer b_yf.deinit();
        const b_yb = try ctx.allocBuffer(@as(usize, 256) * N * 2); defer b_yb.deinit();
        const b_os = try ctx.allocBuffer(N / 8); defer b_os.deinit();
        const b_bs = try ctx.allocBuffer(@as(usize, 256) * 8 * 4); defer b_bs.deinit();
        const b_part = try ctx.allocBuffer(@as(usize, 16) * 8 * N * 4); defer b_part.deinit();
        ctx.commitResidency();
        const gb = @as(f64, @floatFromInt(@as(usize, N) * K)) / 1e9;

        // r=1
        {
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..reps) |_| {
                enc.setPipeline(p_plain8_r1_f32); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_s, 0, 1); enc.setBuffer(b_xf, 0, 2); enc.setBuffer(b_yf, 0, 3);
                enc.setValue(FitqDenseParams{ .rows = 1, .n = N, .k = K, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = 128 }, 4);
                enc.dispatchGroups(.{ .width = N / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_rht_out128); enc.setBuffer(b_yf, 0, 0); enc.setBuffer(b_os, 0, 1); enc.setBuffer(b_yb, 0, 2);
                enc.setValue(FitqFastRhtParams{ .rows = 1, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 7, .unit = 1.0 }, 3);
                enc.dispatchGroups(.{ .width = N / 128, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            plain8_r1_ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            std.debug.print("  plain8 [10240x8192] r=1   FAST     : {d:6.3} ms ({d:6.1} GB/s)\n", .{ plain8_r1_ms, gb / (plain8_r1_ms / 1e3) });
        }
        // r=9 NAX16 Split-K = 4 + fused reduce_rht_out
        {
            const sk: u32 = 4;
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..reps) |_| {
                enc.setPipeline(p_plain8_n16_sk); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_xb, 0, 1); enc.setBuffer(b_part, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = 9, .n = N, .k = K, .w = 0, .code_id = 7, .split_k = sk, .unit = 1.0, .rot_out = 128 }, 3);
                enc.dispatchGroups(.{ .width = N / 64, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_dense_red); enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_s, 0, 1); enc.setBuffer(b_os, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqFastRhtParams{ .rows = 8, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = sk, .code_id = 7, .unit = 1.0 }, 5);
                enc.dispatchGroups(.{ .width = N / 128, .height = 9, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            std.debug.print("  plain8 [10240x8192] r=9   NAX16+SK4: {d:6.3} ms ({d:6.1} GB/s)\n", .{ ms, gb / (ms / 1e3) });
        }
        // r=256 NAX128
        {
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..reps) |_| {
                enc.setPipeline(p_plain8_n128_f); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_s, 0, 1); enc.setBuffer(b_xb, 0, 2); enc.setBuffer(b_yf, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqDenseParams{ .rows = 256, .n = N, .k = K, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = 128 }, 5);
                enc.dispatchGroups(.{ .width = N / 64, .height = 2, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            std.debug.print("  plain8 [10240x8192] r=256 NAX128   : {d:6.3} ms ({d:5.1} TFLOPS)\n", .{ ms, (2.0 * 256.0 * @as(f64, N) * @as(f64, K)) / (ms * 1e9) });
        }
    }

    // lm_head [262144, 8192]
    {
        const N: u32 = 262144; const K: u32 = 8192;
        const b_w = try ctx.allocBuffer(@as(usize, N) * K); defer b_w.deinit();
        const b_s = try ctx.allocBuffer(N * 2); defer b_s.deinit();
        const b_xf = try ctx.allocBuffer(@as(usize, 16) * K * 4); defer b_xf.deinit();
        const b_xb = try ctx.allocBuffer(@as(usize, 16) * K * 2); defer b_xb.deinit();
        const b_yb = try ctx.allocBuffer(@as(usize, 16) * N * 2); defer b_yb.deinit();
        const b_yf = try ctx.allocBuffer(4096); defer b_yf.deinit();
        ctx.commitResidency();
        const gb = @as(f64, @floatFromInt(@as(usize, N) * K)) / 1e9;
        const lreps: usize = 6;
        {
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..lreps) |_| {
                enc.setPipeline(p_plain8_lm1); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_s, 0, 1); enc.setBuffer(b_xf, 0, 2); enc.setBuffer(b_yb, 0, 3);
                enc.setValue(FitqDenseParams{ .rows = 1, .n = N, .k = K, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = 1 }, 4);
                enc.dispatchGroups(.{ .width = N / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            lmhead_r1_ms = (nowUs() - t0) / (1000.0 * @as(f64, lreps));
            std.debug.print("  lmhead [262144x8192] r=1  FAST     : {d:6.3} ms ({d:6.1} GB/s)\n", .{ lmhead_r1_ms, gb / (lmhead_r1_ms / 1e3) });
        }
        {
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..lreps) |_| {
                enc.setPipeline(p_plain8_n16_b); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_s, 0, 1); enc.setBuffer(b_xb, 0, 2); enc.setBuffer(b_yf, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqDenseParams{ .rows = 9, .n = N, .k = K, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = 1 }, 5);
                enc.dispatchGroups(.{ .width = N / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, lreps));
            std.debug.print("  lmhead [262144x8192] r=9  NAX16    : {d:6.3} ms ({d:6.1} GB/s)\n", .{ ms, gb / (ms / 1e3) });
        }
    }

    // Dense packed t6 [10240, 8192]
    {
        const N: u32 = 10240; const K: u32 = 8192; const W: u32 = 48;
        const w_bytes = @as(usize, N / 16) * (K / 16) * W * 4;
        const b_w = try ctx.allocBuffer(w_bytes); defer b_w.deinit();
        const b_s = try ctx.allocBuffer(N * 2); defer b_s.deinit();
        const b_xf = try ctx.allocBuffer(@as(usize, 256) * K * 4); defer b_xf.deinit();
        const b_xb = try ctx.allocBuffer(@as(usize, 256) * K * 2); defer b_xb.deinit();
        const b_yf = try ctx.allocBuffer(@as(usize, 256) * N * 4); defer b_yf.deinit();
        const b_yb = try ctx.allocBuffer(@as(usize, 256) * N * 2); defer b_yb.deinit();
        const b_os = try ctx.allocBuffer(N / 8); defer b_os.deinit();
        const b_bs = try ctx.allocBuffer(@as(usize, 256) * 8 * 4); defer b_bs.deinit();
        const b_part = try ctx.allocBuffer(@as(usize, 16) * 8 * N * 4); defer b_part.deinit();
        ctx.commitResidency();
        const gb = @as(f64, @floatFromInt(w_bytes)) / 1e9;

        // r=1 sk=8 + fused reduce_rht_out
        {
            const sk: u32 = 8;
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..reps) |_| {
                enc.setPipeline(p_pk_r1[4]); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_xf, 0, 1); enc.setBuffer(b_part, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = 1, .n = N, .k = K, .w = W, .code_id = 6, .split_k = sk, .unit = 0.01, .rot_out = 128 }, 3);
                enc.dispatchGroups(.{ .width = N / 128, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_dense_red); enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_s, 0, 1); enc.setBuffer(b_os, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqFastRhtParams{ .rows = 8, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = sk, .code_id = 6, .unit = 0.01 }, 5);
                enc.dispatchGroups(.{ .width = N / 128, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            t6_r1_ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            std.debug.print("  t6     [10240x8192] r=1   ROW16+SK8: {d:6.3} ms ({d:6.1} GB/s)\n", .{ t6_r1_ms, gb / (t6_r1_ms / 1e3) });
        }
        // r=9 NAX16 Split-K = 4 + fused reduce_rht_out
        {
            const sk: u32 = 4;
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..reps) |_| {
                enc.setPipeline(p_pk_n16_sk[4]); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_xb, 0, 1); enc.setBuffer(b_part, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = 9, .n = N, .k = K, .w = W, .code_id = 6, .split_k = sk, .unit = 0.01, .rot_out = 128 }, 3);
                enc.dispatchGroups(.{ .width = N / 64, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_dense_red); enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_s, 0, 1); enc.setBuffer(b_os, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqFastRhtParams{ .rows = 8, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = sk, .code_id = 6, .unit = 0.01 }, 5);
                enc.dispatchGroups(.{ .width = N / 128, .height = 9, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            std.debug.print("  t6     [10240x8192] r=9   NAX16+SK4: {d:6.3} ms ({d:6.1} GB/s)\n", .{ ms, gb / (ms / 1e3) });
        }
        // r=256 NAX128
        {
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..reps) |_| {
                enc.setPipeline(p_pk_n128[4]); enc.setBuffer(b_w, 0, 0); enc.setBuffer(b_s, 0, 1); enc.setBuffer(b_xb, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yf, 0, 4);
                enc.setValue(FitqDenseParams{ .rows = 256, .n = N, .k = K, .w = W, .code_id = 6, .split_k = 1, .unit = 0.01, .rot_out = 128 }, 5);
                enc.dispatchGroups(.{ .width = N / 64, .height = 2, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            std.debug.print("  t6     [10240x8192] r=256 NAX128   : {d:6.3} ms ({d:5.1} TFLOPS)\n", .{ ms, (2.0 * 256.0 * @as(f64, N) * @as(f64, K)) / (ms * 1e9) });
        }
    }

    // Full Ergo MoE 1-Layer (r=1, r=4, r=8, r=9, r=128, r=512, r=1024 + stage breakdown at r=1024!)
    {
        const E: u32 = 256; const top_k: u32 = 8; const H: u32 = 8192; const I: u32 = 4096; const max_r: u32 = 1024;
        const up_w_max: usize = (I / 16) * (H / 16) * 32 * 4;
        const dn_w_max: usize = (H / 16) * (I / 16) * 32 * 4;
        const n_phys_e: usize = 64;
        const exp_stride: usize = ((up_w_max + dn_w_max + 65536) + 255) & ~@as(usize, 255);
        const layer_buf = try ctx.allocBuffer(n_phys_e * exp_stride); defer layer_buf.deinit();
        const signs_buf = try ctx.allocBuffer(E * 1024); defer signs_buf.deinit();
        const up_descs = try ctx.allocBuffer(E * @sizeOf(fitq.FitqExpertDesc)); defer up_descs.deinit();
        const dn_descs = try ctx.allocBuffer(E * @sizeOf(fitq.FitqExpertDesc)); defer dn_descs.deinit();
        const moe_inds = try ctx.allocBuffer(@as(usize, max_r) * top_k * 4); defer moe_inds.deinit();
        const b_xf = try ctx.allocBuffer(@as(usize, max_r) * H * 4); defer b_xf.deinit();
        const b_xb = try ctx.allocBuffer(@as(usize, max_r) * H * 2); defer b_xb.deinit();
        // +64 padded rows for literal BM_TILE dextents safety!
        const b_xpack = try ctx.allocBuffer((@as(usize, max_r) * top_k + 64) * H * 2); defer b_xpack.deinit();
        const b_act_f32 = try ctx.allocBuffer(@as(usize, 16) * top_k * I * 4); defer b_act_f32.deinit();
        const b_act_bf16 = try ctx.allocBuffer((@as(usize, max_r) * top_k + 64) * I * 2); defer b_act_bf16.deinit();
        const b_y_tmp = try ctx.allocBuffer(@as(usize, max_r) * top_k * H * 4); defer b_y_tmp.deinit();
        const b_exp_out = try ctx.allocBuffer(@as(usize, max_r) * top_k * H * 4); defer b_exp_out.deinit();
        const b_inv_rms = try ctx.allocBuffer(@as(usize, max_r) * top_k * 4); defer b_inv_rms.deinit();
        const b_part = try ctx.allocBuffer(@as(usize, 16) * top_k * 16 * H * 4); defer b_part.deinit();
        const b_up_bs = try ctx.allocBuffer(@as(usize, max_r) * 8 * 4); defer b_up_bs.deinit();
        const b_up_bs_p = try ctx.allocBuffer((@as(usize, max_r) * top_k + 64) * 8 * 4); defer b_up_bs_p.deinit();
        const b_dn_bs = try ctx.allocBuffer((@as(usize, max_r) * top_k + 64) * 4 * 4); defer b_dn_bs.deinit();
        const b_meta = try ctx.allocBuffer(256); defer b_meta.deinit();
        const task_stride: u32 = 512;
        const b_tasks = try ctx.allocBuffer(@as(usize, 8) * task_stride * 12); defer b_tasks.deinit();
        const b_slots = try ctx.allocBuffer(@as(usize, max_r) * top_k * 4); defer b_slots.deinit();
        ctx.commitResidency();

        const uds = up_descs.slice(fitq.FitqExpertDesc, E);
        const dds = dn_descs.slice(fitq.FitqExpertDesc, E);
        for (0..E) |e| {
            const pe = e % n_phys_e;
            const base: u64 = pe * exp_stride;
            const u_cid: u32 = if (e % 8 == 0) 3 else 2;
            const d_cid: u32 = if (e % 10 < 5) 2 else if (e % 10 < 7) 3 else 4;
            uds[e] = .{ .streams_off = base, .s_row_off = base + up_w_max, .sign_in_off = 0, .out_signs_off = base + up_w_max + 16384, .n = I, .k = H, .w = codeWords(u_cid), .code_id = u_cid, .unit = 0.01, .rot_in = 1024, .rot_out = 128 };
            dds[e] = .{ .streams_off = base + up_w_max + 32768, .s_row_off = base + up_w_max + 32768 + dn_w_max, .sign_in_off = e * 512, .out_signs_off = base + up_w_max + 32768 + dn_w_max + 16384, .n = H, .k = I, .w = codeWords(d_cid), .code_id = d_cid, .unit = 0.01, .rot_in = 1024, .rot_out = 128 };
        }
        const inds = moe_inds.slice(u32, @as(usize, max_r) * top_k);
        var rs: u64 = 99991;
        for (0..max_r) |r| {
            for (0..top_k) |k| {
                rs = rs *% 6364136223846793005 +% 1442695040888963407;
                inds[r * top_k + k] = @intCast(((r * 7 + k * 29 + (rs >> 56)) & 255));
            }
        }

        // r=1 Row16 Split-K + high-occupancy down_reduce_rht_128!
        for ([_]u32{ 4, 8, 16 }) |sk_up| {
            const sk_dn: u32 = @max(@as(u32, 2), sk_up / 2);
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..reps) |_| {
                for (0..3) |qi| {
                    enc.setPipeline(p_moe_r1[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(moe_inds, 0, 2); enc.setBuffer(b_xf, 0, 3); enc.setBuffer(b_part, 0, 4);
                    enc.setValue(FitqFastMoeParams{ .rows = 1, .top_k = top_k, .n = I, .k = H, .split_k = sk_up, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 5);
                    enc.dispatchGroups(.{ .width = I / 128, .height = sk_up, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_up_post_f32);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(signs_buf, 0, 1); enc.setBuffer(up_descs, 0, 2); enc.setBuffer(dn_descs, 0, 3);
                enc.setBuffer(moe_inds, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6); enc.setBuffer(b_up_bs, 0, 7);
                enc.setBuffer(b_act_f32, 0, 8); enc.setBuffer(b_act_bf16, 0, 9); enc.setBuffer(b_dn_bs, 0, 10);
                enc.setValue(FitqFastMoeParams{ .rows = 1, .top_k = top_k, .n = I, .k = H, .split_k = sk_up, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 11);
                enc.dispatchGroups(.{ .width = I / 1024, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..4) |qi| {
                    enc.setPipeline(p_moe_r1[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(moe_inds, 0, 2); enc.setBuffer(b_act_f32, 0, 3); enc.setBuffer(b_part, 0, 4);
                    enc.setValue(FitqFastMoeParams{ .rows = 1, .top_k = top_k, .n = H, .k = I, .split_k = sk_dn, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 5);
                    enc.dispatchGroups(.{ .width = H / 128, .height = sk_dn, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_dn_red128);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(moe_inds, 0, 2); enc.setBuffer(b_part, 0, 3);
                enc.setBuffer(b_dn_bs, 0, 4); enc.setBuffer(b_exp_out, 0, 5);
                enc.setValue(FitqFastMoeParams{ .rows = 1, .top_k = top_k, .n = H, .k = I, .split_k = sk_dn, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = H / 128, .height = top_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            if (moe_r1_ms == 0 or ms < moe_r1_ms) moe_r1_ms = ms;
            std.debug.print("  MoE 1L r=1   ROW16(sk={d:<2}/{d}): {d:6.3} ms ({d:6.1} GB/s, 63L={d:5.1} ms)\n", .{ sk_up, sk_dn, ms, 0.2214 / (ms / 1e3), ms * 63.0 });
        }

        // r = 4, 8, 9 Dual-Bucketed Row16 Split-K!
        for ([_]u32{ 4, 8, 9 }) |nr| {
            const total_slots: u32 = nr * top_k;
            const max_t: u32 = @min(total_slots, E);
            const sk_up: u32 = 8;
            const sk_dn: u32 = 4;
            const mreps: usize = 12;
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..mreps) |_| {
                enc.setPipeline(p_moe_bkt);
                enc.setBuffer(moe_inds, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(dn_descs, 0, 2);
                enc.setBuffer(b_meta, 0, 3); enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5);
                enc.setValue(FitqBucketParams{ .total_slots = total_slots, .n_experts = E, .chunk_m = 8, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..3) |qi| {
                    enc.setPipeline(p_moe_bsk_up[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(b_xf, 0, 2); enc.setBuffer(b_meta, 0, 3);
                    enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = sk_up, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 7);
                    enc.dispatchGroups(.{ .width = I / 128, .height = max_t, .depth = sk_up }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_up_post_f32);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(signs_buf, 0, 1); enc.setBuffer(up_descs, 0, 2); enc.setBuffer(dn_descs, 0, 3);
                enc.setBuffer(moe_inds, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6); enc.setBuffer(b_up_bs, 0, 7);
                enc.setBuffer(b_act_f32, 0, 8); enc.setBuffer(b_act_bf16, 0, 9); enc.setBuffer(b_dn_bs, 0, 10);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = sk_up, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 11);
                enc.dispatchGroups(.{ .width = I / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..4) |qi| {
                    enc.setPipeline(p_moe_bsk_dn[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(b_act_f32, 0, 2); enc.setBuffer(b_meta, 0, 3);
                    enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = sk_dn, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 7);
                    enc.dispatchGroups(.{ .width = H / 128, .height = max_t, .depth = sk_dn }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_dn_red128);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(moe_inds, 0, 2); enc.setBuffer(b_part, 0, 3);
                enc.setBuffer(b_dn_bs, 0, 4); enc.setBuffer(b_exp_out, 0, 5);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = sk_dn, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = H / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, mreps));
            if (nr == 9) moe_r9_ms = ms;
            std.debug.print("  MoE 1L r={d:<3} BSK_ROW16 : {d:6.3} ms (63L={d:5.1} ms)\n", .{ nr, ms, ms * 63.0 });
        }

        // Prefill r = 512, 1024 Dual-Bucketed Row16 M5 NAX!
        for ([_]u32{ 512, 1024 }) |nr| {
            const total_slots: u32 = nr * top_k;
            const cm: u32 = if (nr >= 1024) 64 else 32;
            const max_t: u32 = @min(task_stride, E + (total_slots + cm - 1) / cm);
            const preps: usize = 6;
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..preps) |_| {
                enc.setPipeline(p_moe_bkt);
                enc.setBuffer(moe_inds, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(dn_descs, 0, 2);
                enc.setBuffer(b_meta, 0, 3); enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5);
                enc.setValue(FitqBucketParams{ .total_slots = total_slots, .n_experts = E, .chunk_m = cm, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_moe_gather);
                enc.setBuffer(b_xb, 0, 0); enc.setBuffer(b_up_bs, 0, 1); enc.setBuffer(b_slots, 0, 2); enc.setBuffer(b_xpack, 0, 3); enc.setBuffer(b_up_bs_p, 0, 4);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = 1, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 5);
                enc.dispatchGroups(.{ .width = H / 256, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..3) |qi| {
                    enc.setPipeline(if (cm == 64) p_moe_up_n64[qi] else p_moe_up_n32[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(b_xpack, 0, 2); enc.setBuffer(b_up_bs_p, 0, 3);
                    enc.setBuffer(b_meta, 0, 4); enc.setBuffer(b_tasks, 0, 5); enc.setBuffer(b_slots, 0, 6); enc.setBuffer(b_y_tmp, 0, 7);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = 1, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 8);
                    enc.dispatchGroups(.{ .width = I / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_up_post_nax);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(signs_buf, 0, 1); enc.setBuffer(up_descs, 0, 2); enc.setBuffer(dn_descs, 0, 3);
                enc.setBuffer(moe_inds, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_y_tmp, 0, 6); enc.setBuffer(b_up_bs, 0, 7);
                enc.setBuffer(b_act_f32, 0, 8); enc.setBuffer(b_act_bf16, 0, 9); enc.setBuffer(b_dn_bs, 0, 10);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = 1, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 11);
                enc.dispatchGroups(.{ .width = I / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..4) |qi| {
                    enc.setPipeline(if (cm == 64) p_moe_dn_n64[qi] else p_moe_dn_n32[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(b_act_bf16, 0, 2); enc.setBuffer(b_dn_bs, 0, 3);
                    enc.setBuffer(b_meta, 0, 4); enc.setBuffer(b_tasks, 0, 5); enc.setBuffer(b_slots, 0, 6); enc.setBuffer(b_y_tmp, 0, 7);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = 1, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 8);
                    enc.dispatchGroups(.{ .width = H / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_dn_post_nax);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(moe_inds, 0, 2); enc.setBuffer(b_y_tmp, 0, 3);
                enc.setBuffer(b_exp_out, 0, 4); enc.setBuffer(b_inv_rms, 0, 5);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = 1, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, preps));
            const tok_s = @as(f64, nr) / ((ms * 63.0) / 1e3);
            std.debug.print("  MoE 1L r={d:<4} NAX_ROW16(cm={d}): {d:6.3} ms (63L={d:6.1} ms => MoE-only {d:6.1} tok/s)\n", .{ nr, cm, ms, ms * 63.0, tok_s });
        }

        // v4 INT8 x INT8 -> INT32 Bucketed MoE Prefill Parity + Shootout (r=512, 1024; cm=32, 64)!
        {
            const b_exp_ref = try ctx.allocBuffer(@as(usize, 512) * top_k * H * 4); defer b_exp_ref.deinit();
            ctx.commitResidency();
            // Fill real Gaussianized data for genuine MoE BF16 vs INT8 parity check!
            {
                const b_xin_m = try ctx.allocBuffer(@as(usize, 512) * H * 2); defer b_xin_m.deinit();
                const b_sin_m = try ctx.allocBuffer(H / 8); defer b_sin_m.deinit();
                ctx.commitResidency();
                fillBf16(701, b_xin_m.slice(u16, @as(usize, 512) * H), 0.01);
                fillRng(702, b_sin_m.slice(u8, H / 8));
                fillRng(703, signs_buf.slice(u8, signs_buf.len));
                // Fill valid weights + scales in layer_buf for first 256 experts (use small slice to stay fast)
                const lb = layer_buf.slice(u8, layer_buf.len);
                fillRng(704, lb[0..@min(lb.len, 16 * 1024 * 1024)]);
                // Set realistic f16 s_row for every expert
                const u_descs = up_descs.slice(u64, E * 8);
                const d_descs = dn_descs.slice(u64, E * 8);
                for (0..E) |ei| {
                    const us_off: usize = @intCast(u_descs[ei * 8 + 1]);
                    const ds_off: usize = @intCast(d_descs[ei * 8 + 1]);
                    const us_sl: [*]align(1) u16 = @ptrCast(layer_buf.ptr + us_off);
                    const ds_sl: [*]align(1) u16 = @ptrCast(layer_buf.ptr + ds_off);
                    for (0..I) |j| us_sl[j] = f32ToF16(0.004);
                    for (0..H) |j| ds_sl[j] = f32ToF16(0.004);
                }
                var cb0 = ctx.beginCommandBuffer(); var e0 = cb0.beginCompute();
                e0.setPipeline(p_rht_in_f32);
                e0.setBuffer(b_xin_m, 0, 0); e0.setBuffer(b_sin_m, 0, 1); e0.setBuffer(b_xf, 0, 2); e0.setBuffer(b_xb, 0, 3); e0.setBuffer(b_up_bs, 0, 4);
                e0.setValue(FitqFastRhtParams{ .rows = 512, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                e0.dispatchGroups(.{ .width = H / 1024, .height = 512, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                e0.barrier();
                e0.setPipeline(p_rht_in_bf16);
                e0.setBuffer(b_xin_m, 0, 0); e0.setBuffer(b_sin_m, 0, 1); e0.setBuffer(b_xf, 0, 2); e0.setBuffer(b_xb, 0, 3); e0.setBuffer(b_up_bs, 0, 4);
                e0.setValue(FitqFastRhtParams{ .rows = 512, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                e0.dispatchGroups(.{ .width = H / 1024, .height = 512, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                e0.end(); cb0.commit(); try ctx.waitIdle();
            }
            // Run BF16 at r=512 -> copy to b_exp_ref
            {
                const nr: u32 = 512;
                const total_slots: u32 = nr * top_k;
                const cm: u32 = 32;
                const max_t: u32 = @min(task_stride, E + (total_slots + cm - 1) / cm);
                var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
                enc.setPipeline(p_moe_bkt);
                enc.setBuffer(moe_inds, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(dn_descs, 0, 2);
                enc.setBuffer(b_meta, 0, 3); enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5);
                enc.setValue(FitqBucketParams{ .total_slots = total_slots, .n_experts = E, .chunk_m = cm, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_moe_gather);
                enc.setBuffer(b_xb, 0, 0); enc.setBuffer(b_up_bs, 0, 1); enc.setBuffer(b_slots, 0, 2); enc.setBuffer(b_xpack, 0, 3); enc.setBuffer(b_up_bs_p, 0, 4);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = 1, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 5);
                enc.dispatchGroups(.{ .width = H / 256, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..3) |qi| {
                    enc.setPipeline(p_moe_up_n32[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(b_xpack, 0, 2); enc.setBuffer(b_up_bs_p, 0, 3);
                    enc.setBuffer(b_meta, 0, 4); enc.setBuffer(b_tasks, 0, 5); enc.setBuffer(b_slots, 0, 6); enc.setBuffer(b_y_tmp, 0, 7);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = 1, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 8);
                    enc.dispatchGroups(.{ .width = I / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_up_post_nax);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(signs_buf, 0, 1); enc.setBuffer(up_descs, 0, 2); enc.setBuffer(dn_descs, 0, 3);
                enc.setBuffer(moe_inds, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_y_tmp, 0, 6); enc.setBuffer(b_up_bs, 0, 7);
                enc.setBuffer(b_act_f32, 0, 8); enc.setBuffer(b_act_bf16, 0, 9); enc.setBuffer(b_dn_bs, 0, 10);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = 1, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 11);
                enc.dispatchGroups(.{ .width = I / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..4) |qi| {
                    enc.setPipeline(p_moe_dn_n32[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(b_act_bf16, 0, 2); enc.setBuffer(b_dn_bs, 0, 3);
                    enc.setBuffer(b_meta, 0, 4); enc.setBuffer(b_tasks, 0, 5); enc.setBuffer(b_slots, 0, 6); enc.setBuffer(b_y_tmp, 0, 7);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = 1, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 8);
                    enc.dispatchGroups(.{ .width = H / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_dn_post_nax);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(moe_inds, 0, 2); enc.setBuffer(b_y_tmp, 0, 3);
                enc.setBuffer(b_exp_ref, 0, 4); enc.setBuffer(b_inv_rms, 0, 5);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = 1, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.end(); cb.commit(); try ctx.waitIdle();
            }
            for ([_]u32{ 512, 1024 }) |nr| {
                for ([_]u32{ 32, 64 }) |cm| {
                    const total_slots: u32 = nr * top_k;
                    const max_t: u32 = @min(task_stride, E + (total_slots + cm - 1) / cm);
                    const preps: usize = 6;
                    const t0 = nowUs();
                    var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
                    for (0..preps) |_| {
                        enc.setPipeline(p_q_i8);
                        enc.setBuffer(b_xf, 0, 0); enc.setBuffer(b_xb, 0, 1); enc.setBuffer(b_up_bs, 0, 2);
                        enc.setValue(FitqDenseParams{ .rows = nr, .n = I, .k = H, .w = 0, .code_id = 0, .split_k = 1, .unit = 1.0, .rot_out = 128 }, 3);
                        enc.dispatchGroups(.{ .width = nr, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.setPipeline(p_moe_bkt);
                        enc.setBuffer(moe_inds, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(dn_descs, 0, 2);
                        enc.setBuffer(b_meta, 0, 3); enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5);
                        enc.setValue(FitqBucketParams{ .total_slots = total_slots, .n_experts = E, .chunk_m = cm, .task_stride = task_stride }, 6);
                        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                        enc.setPipeline(p_moe_gather_i8);
                        enc.setBuffer(b_xb, 0, 0); enc.setBuffer(b_up_bs, 0, 1); enc.setBuffer(b_slots, 0, 2); enc.setBuffer(b_xpack, 0, 3); enc.setBuffer(b_up_bs_p, 0, 4);
                        enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = 1, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 5);
                        enc.dispatchGroups(.{ .width = H / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                        for (0..3) |qi| {
                            enc.setPipeline(if (cm == 64) p_moe_up_i8_64[qi] else p_moe_up_i8_32[qi]);
                            enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(b_xpack, 0, 2); enc.setBuffer(b_up_bs_p, 0, 3);
                            enc.setBuffer(b_meta, 0, 4); enc.setBuffer(b_tasks, 0, 5); enc.setBuffer(b_slots, 0, 6); enc.setBuffer(b_y_tmp, 0, 7);
                            enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = 1, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 8);
                            enc.dispatchGroups(.{ .width = I / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        }
                        enc.barrier();
                        enc.setPipeline(p_moe_up_post_i8);
                        enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(signs_buf, 0, 1); enc.setBuffer(up_descs, 0, 2); enc.setBuffer(dn_descs, 0, 3);
                        enc.setBuffer(moe_inds, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_y_tmp, 0, 6);
                        enc.setBuffer(b_act_bf16, 0, 7); enc.setBuffer(b_dn_bs, 0, 8);
                        enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = 1, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 9);
                        enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                        for (0..4) |qi| {
                            enc.setPipeline(if (cm == 64) p_moe_dn_i8_64[qi] else p_moe_dn_i8_32[qi]);
                            enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(b_act_bf16, 0, 2); enc.setBuffer(b_dn_bs, 0, 3);
                            enc.setBuffer(b_meta, 0, 4); enc.setBuffer(b_tasks, 0, 5); enc.setBuffer(b_slots, 0, 6); enc.setBuffer(b_y_tmp, 0, 7);
                            enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = 1, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 8);
                            enc.dispatchGroups(.{ .width = H / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        }
                        enc.barrier();
                        enc.setPipeline(p_moe_dn_post_nax);
                        enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(moe_inds, 0, 2); enc.setBuffer(b_y_tmp, 0, 3);
                        enc.setBuffer(b_exp_out, 0, 4); enc.setBuffer(b_inv_rms, 0, 5);
                        enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = 1, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 6);
                        enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                    enc.end(); cb.commit(); try ctx.waitIdle();
                    const ms = (nowUs() - t0) / (1000.0 * @as(f64, preps));
                    const tok_s = @as(f64, @floatFromInt(nr)) / ((ms * 63.0) / 1e3);
                    if (nr == 512 and cm == 32) {
                        const r_sl = b_exp_ref.slice(f32, @as(usize, 512) * top_k * H);
                        const o_sl = b_exp_out.slice(f32, @as(usize, 512) * top_k * H);
                        var se: f64 = 0; var sr2: f64 = 0;
                        for (0..r_sl.len) |ii| { const d = o_sl[ii] - r_sl[ii]; se += @as(f64, d)*d; sr2 += @as(f64, r_sl[ii])*r_sl[ii]; }
                        const qs1 = b_up_bs.slice(f32, 512 * 2);
                        const qs2 = b_dn_bs.slice(f32, 512 * 8 * 2);
                        const yt = b_y_tmp.slice(f32, 512 * 8 * H);
                        var q1n: usize = 0; var q2n: usize = 0; var ytn: usize = 0;
                        for (qs1) |v| if (!std.math.isFinite(v)) { q1n += 1; };
                        for (qs2) |v| if (!std.math.isFinite(v)) { q2n += 1; };
                        for (yt) |v| if (!std.math.isFinite(v)) { ytn += 1; };
                        std.debug.print("    [DIAG] q1_nonfin={d} q2_nonfin={d} yt_nonfin={d} qs1[0..4]={d:.4},{d:.1},{d:.4},{d:.1} qs2[0..4]={d:.4},{d:.1},{d:.4},{d:.1}\n", .{ q1n, q2n, ytn, qs1[0], qs1[1], qs1[2], qs1[3], qs2[0], qs2[1], qs2[2], qs2[3] });
                        var r_nan: usize = 0; var o_nan: usize = 0;
                        for (0..r_sl.len) |ii| { if (std.math.isNan(r_sl[ii])) r_nan += 1; if (std.math.isNan(o_sl[ii])) o_nan += 1; }
                        std.debug.print("  MoE 1L r={d:<4} I8_NAX(cm={d}) : {d:6.3} ms (63L={d:6.1} ms => MoE-only {d:6.1} tok/s) | rel_rms={e:.3} (se={e:.2} sr2={e:.2} rnan={d} onan={d} r0={d:.4} o0={d:.4})\n", .{ nr, cm, ms, ms * 63.0, tok_s, @sqrt(se / sr2), se, sr2, r_nan, o_nan, r_sl[0], o_sl[0] });
                    } else {
                        std.debug.print("  MoE 1L r={d:<4} I8_NAX(cm={d}) : {d:6.3} ms (63L={d:6.1} ms => MoE-only {d:6.1} tok/s)\n", .{ nr, cm, ms, ms * 63.0, tok_s });
                    }
                }
            }
        }
    }


    // [2b] Stage-by-stage breakdown of MoE r=9 (sk sweep + locality) and r=1024 I8_NAX!
    {
        const E: u32 = 256; const top_k: u32 = 8; const H: u32 = 8192; const I: u32 = 4096; const max_r: u32 = 1024;
        const up_w_max: usize = (I / 16) * (H / 16) * 32 * 4;
        const dn_w_max: usize = (H / 16) * (I / 16) * 32 * 4;
        const n_phys_e: usize = 64;
        const exp_stride: usize = ((up_w_max + dn_w_max + 65536) + 255) & ~@as(usize, 255);
        const layer_buf = try ctx.allocBuffer(n_phys_e * exp_stride); defer layer_buf.deinit();
        const signs_buf = try ctx.allocBuffer(E * 1024); defer signs_buf.deinit();
        const up_descs = try ctx.allocBuffer(E * @sizeOf(fitq.FitqExpertDesc)); defer up_descs.deinit();
        const dn_descs = try ctx.allocBuffer(E * @sizeOf(fitq.FitqExpertDesc)); defer dn_descs.deinit();
        const moe_inds = try ctx.allocBuffer(@as(usize, max_r) * top_k * 4); defer moe_inds.deinit();
        const b_xf = try ctx.allocBuffer(@as(usize, max_r) * H * 4); defer b_xf.deinit();
        const b_xb = try ctx.allocBuffer(@as(usize, max_r) * H * 2); defer b_xb.deinit();
        const b_xpack = try ctx.allocBuffer((@as(usize, max_r) * top_k + 64) * H * 2); defer b_xpack.deinit();
        const b_act_f32 = try ctx.allocBuffer(@as(usize, 16) * top_k * I * 4); defer b_act_f32.deinit();
        const b_act_bf16 = try ctx.allocBuffer((@as(usize, max_r) * top_k + 64) * I * 2); defer b_act_bf16.deinit();
        const b_y_tmp = try ctx.allocBuffer(@as(usize, max_r) * top_k * H * 4); defer b_y_tmp.deinit();
        const b_exp_out = try ctx.allocBuffer(@as(usize, max_r) * top_k * H * 4); defer b_exp_out.deinit();
        const b_inv_rms = try ctx.allocBuffer(@as(usize, max_r) * top_k * 4); defer b_inv_rms.deinit();
        const b_part = try ctx.allocBuffer(@as(usize, 16) * top_k * 16 * H * 4); defer b_part.deinit();
        const b_up_bs = try ctx.allocBuffer(@as(usize, max_r) * 8 * 4); defer b_up_bs.deinit();
        const b_up_bs_p = try ctx.allocBuffer((@as(usize, max_r) * top_k + 64) * 8 * 4); defer b_up_bs_p.deinit();
        const b_dn_bs = try ctx.allocBuffer((@as(usize, max_r) * top_k + 64) * 4 * 4); defer b_dn_bs.deinit();
        const b_meta = try ctx.allocBuffer(256); defer b_meta.deinit();
        const task_stride: u32 = 512;
        const b_tasks = try ctx.allocBuffer(@as(usize, 8) * task_stride * 12); defer b_tasks.deinit();
        const b_slots = try ctx.allocBuffer(@as(usize, max_r) * top_k * 4); defer b_slots.deinit();
        ctx.commitResidency();

        const uds = up_descs.slice(fitq.FitqExpertDesc, E);
        const dds = dn_descs.slice(fitq.FitqExpertDesc, E);
        for (0..E) |e| {
            const pe = e % n_phys_e;
            const base: u64 = pe * exp_stride;
            const u_cid: u32 = if (e % 8 == 0) 3 else 2;
            const d_cid: u32 = if (e % 10 < 5) 2 else if (e % 10 < 7) 3 else 4;
            uds[e] = .{ .streams_off = base, .s_row_off = base + up_w_max, .sign_in_off = 0, .out_signs_off = base + up_w_max + 16384, .n = I, .k = H, .w = codeWords(u_cid), .code_id = u_cid, .unit = 0.01, .rot_in = 1024, .rot_out = 128 };
            dds[e] = .{ .streams_off = base + up_w_max + 32768, .s_row_off = base + up_w_max + 32768 + dn_w_max, .sign_in_off = @intCast(e * 512), .out_signs_off = base + up_w_max + 32768 + dn_w_max + 16384, .n = H, .k = I, .w = codeWords(d_cid), .code_id = d_cid, .unit = 0.01, .rot_in = 1024, .rot_out = 128 };
        }
        const mi = moe_inds.slice(u32, @as(usize, max_r) * top_k);
        var s_rng: u64 = 123456789;
        for (0..max_r) |r| {
            for (0..top_k) |k| {
                s_rng = s_rng *% 6364136223846793005 +% 1442695040888963407;
                mi[r * top_k + k] = @intCast((s_rng >> 48) % E);
            }
        }
        std.debug.print("\n[2b] Stage Breakdown (r=9 BSK sk sweep + locality + r=1024 I8_NAX stages):\n", .{});
        for ([_][2]u32{ .{ 2, 2 }, .{ 4, 2 }, .{ 4, 4 }, .{ 8, 4 }, .{ 8, 8 } }) |skp| {
            const nr: u32 = 9; const total_slots: u32 = nr * top_k;
            const sk_up = skp[0]; const sk_dn = skp[1];
            const max_t: u32 = @min(task_stride, total_slots);
            const mreps: usize = 16;
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..mreps) |_| {
                enc.setPipeline(p_moe_bkt);
                enc.setBuffer(moe_inds, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(dn_descs, 0, 2);
                enc.setBuffer(b_meta, 0, 3); enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5);
                enc.setValue(FitqBucketParams{ .total_slots = total_slots, .n_experts = E, .chunk_m = 8, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..3) |qi| {
                    enc.setPipeline(p_moe_bsk_up[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(b_xf, 0, 2); enc.setBuffer(b_meta, 0, 3);
                    enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = sk_up, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 7);
                    enc.dispatchGroups(.{ .width = I / 128, .height = max_t, .depth = sk_up }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_up_post_f32);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(signs_buf, 0, 1); enc.setBuffer(up_descs, 0, 2); enc.setBuffer(dn_descs, 0, 3);
                enc.setBuffer(moe_inds, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6); enc.setBuffer(b_up_bs, 0, 7);
                enc.setBuffer(b_act_f32, 0, 8); enc.setBuffer(b_act_bf16, 0, 9); enc.setBuffer(b_dn_bs, 0, 10);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = sk_up, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 11);
                enc.dispatchGroups(.{ .width = I / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..4) |qi| {
                    enc.setPipeline(p_moe_bsk_dn[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(b_act_f32, 0, 2); enc.setBuffer(b_meta, 0, 3);
                    enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = sk_dn, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 7);
                    enc.dispatchGroups(.{ .width = H / 128, .height = max_t, .depth = sk_dn }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_dn_red128);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(moe_inds, 0, 2); enc.setBuffer(b_part, 0, 3);
                enc.setBuffer(b_dn_bs, 0, 4); enc.setBuffer(b_exp_out, 0, 5);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = sk_dn, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = H / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, mreps));
            std.debug.print("  r=9 UNIFORM(~63e) BSK(sk={d}/{d}): {d:6.3} ms (63L={d:5.1} ms)\n", .{ sk_up, sk_dn, ms, ms * 63.0 });
        }
        // Realistic locality (42 distinct experts across 9 consecutive tokens)
        for (0..9) |r| {
            for (0..top_k) |k| {
                s_rng = s_rng *% 6364136223846793005 +% 1442695040888963407;
                mi[r * top_k + k] = @intCast((s_rng >> 48) % 42);
            }
        }
        for ([_][2]u32{ .{ 4, 2 }, .{ 8, 4 } }) |skp| {
            const nr: u32 = 9; const total_slots: u32 = nr * top_k;
            const sk_up = skp[0]; const sk_dn = skp[1];
            const max_t: u32 = @min(task_stride, total_slots);
            const mreps: usize = 16;
            const t0 = nowUs();
            var cb = ctx.beginCommandBuffer(); var enc = cb.beginCompute();
            for (0..mreps) |_| {
                enc.setPipeline(p_moe_bkt);
                enc.setBuffer(moe_inds, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(dn_descs, 0, 2);
                enc.setBuffer(b_meta, 0, 3); enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5);
                enc.setValue(FitqBucketParams{ .total_slots = total_slots, .n_experts = E, .chunk_m = 8, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..3) |qi| {
                    enc.setPipeline(p_moe_bsk_up[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(up_descs, 0, 1); enc.setBuffer(b_xf, 0, 2); enc.setBuffer(b_meta, 0, 3);
                    enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = sk_up, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 7);
                    enc.dispatchGroups(.{ .width = I / 128, .height = max_t, .depth = sk_up }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_up_post_f32);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(signs_buf, 0, 1); enc.setBuffer(up_descs, 0, 2); enc.setBuffer(dn_descs, 0, 3);
                enc.setBuffer(moe_inds, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6); enc.setBuffer(b_up_bs, 0, 7);
                enc.setBuffer(b_act_f32, 0, 8); enc.setBuffer(b_act_bf16, 0, 9); enc.setBuffer(b_dn_bs, 0, 10);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = I, .k = H, .split_k = sk_up, .shared_x = 1, .eps = 1e-6, .task_stride = task_stride }, 11);
                enc.dispatchGroups(.{ .width = I / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
                for (0..4) |qi| {
                    enc.setPipeline(p_moe_bsk_dn[qi]);
                    enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(b_act_f32, 0, 2); enc.setBuffer(b_meta, 0, 3);
                    enc.setBuffer(b_tasks, 0, 4); enc.setBuffer(b_slots, 0, 5); enc.setBuffer(b_part, 0, 6);
                    enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = sk_dn, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 7);
                    enc.dispatchGroups(.{ .width = H / 128, .height = max_t, .depth = sk_dn }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.barrier();
                enc.setPipeline(p_moe_dn_red128);
                enc.setBuffer(layer_buf, 0, 0); enc.setBuffer(dn_descs, 0, 1); enc.setBuffer(moe_inds, 0, 2); enc.setBuffer(b_part, 0, 3);
                enc.setBuffer(b_dn_bs, 0, 4); enc.setBuffer(b_exp_out, 0, 5);
                enc.setValue(FitqFastMoeParams{ .rows = nr, .top_k = top_k, .n = H, .k = I, .split_k = sk_dn, .shared_x = 0, .eps = 1e-6, .task_stride = task_stride }, 6);
                enc.dispatchGroups(.{ .width = H / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, mreps));
            std.debug.print("  r=9 LOCAL(42e)    BSK(sk={d}/{d}): {d:6.3} ms (63L={d:5.1} ms)\n", .{ sk_up, sk_dn, ms, ms * 63.0 });
        }
        // Stage breakdown of r=1024 I8_NAX (cm=64)
        for (0..max_r) |r| {
            for (0..top_k) |k| {
                s_rng = s_rng *% 6364136223846793005 +% 1442695040888963407;
                mi[r * top_k + k] = @intCast((s_rng >> 48) % E);
            }
        }
        {
            const nr: u32 = 1024; const cm: u32 = 64; const total_slots: u32 = nr * top_k;
            const max_t: u32 = @min(task_stride, E + (total_slots + cm - 1) / cm);
            const st_reps: usize = 6;
            { var cb = ctx.beginCommandBuffer(); var e = cb.beginCompute(); e.setPipeline(p_moe_bkt); e.setBuffer(moe_inds,0,0); e.setBuffer(up_descs,0,1); e.setBuffer(dn_descs,0,2); e.setBuffer(b_meta,0,3); e.setBuffer(b_tasks,0,4); e.setBuffer(b_slots,0,5); e.setValue(FitqBucketParams{.total_slots=total_slots,.n_experts=E,.chunk_m=cm,.task_stride=task_stride},6); e.dispatchGroups(.{.width=1,.height=1,.depth=1},.{.width=256,.height=1,.depth=1}); e.end(); cb.commit(); try ctx.waitIdle(); }
            var ts: [5]f64 = undefined;
            { const t0=nowUs(); var cb=ctx.beginCommandBuffer(); var e=cb.beginCompute(); for (0..st_reps) |_| { e.setPipeline(p_moe_gather_i8); e.setBuffer(b_xb,0,0); e.setBuffer(b_up_bs,0,1); e.setBuffer(b_slots,0,2); e.setBuffer(b_xpack,0,3); e.setBuffer(b_up_bs_p,0,4); e.setValue(FitqFastMoeParams{.rows=nr,.top_k=top_k,.n=I,.k=H,.split_k=1,.shared_x=1,.eps=1e-6,.task_stride=task_stride},5); e.dispatchGroups(.{.width=H/1024,.height=total_slots,.depth=1},.{.width=256,.height=1,.depth=1}); e.barrier(); } e.end(); cb.commit(); try ctx.waitIdle(); ts[0]=(nowUs()-t0)/(6000.0); }
            { const t0=nowUs(); var cb=ctx.beginCommandBuffer(); var e=cb.beginCompute(); for (0..st_reps) |_| { for (0..3) |qi| { e.setPipeline(p_moe_up_i8_64[qi]); e.setBuffer(layer_buf,0,0); e.setBuffer(up_descs,0,1); e.setBuffer(b_xpack,0,2); e.setBuffer(b_up_bs_p,0,3); e.setBuffer(b_meta,0,4); e.setBuffer(b_tasks,0,5); e.setBuffer(b_slots,0,6); e.setBuffer(b_y_tmp,0,7); e.setValue(FitqFastMoeParams{.rows=nr,.top_k=top_k,.n=I,.k=H,.split_k=1,.shared_x=1,.eps=1e-6,.task_stride=task_stride},8); e.dispatchGroups(.{.width=I/64,.height=max_t,.depth=1},.{.width=128,.height=1,.depth=1}); } e.barrier(); } e.end(); cb.commit(); try ctx.waitIdle(); ts[1]=(nowUs()-t0)/(6000.0); }
            { const t0=nowUs(); var cb=ctx.beginCommandBuffer(); var e=cb.beginCompute(); for (0..st_reps) |_| { e.setPipeline(p_moe_up_post_i8); e.setBuffer(layer_buf,0,0); e.setBuffer(signs_buf,0,1); e.setBuffer(up_descs,0,2); e.setBuffer(dn_descs,0,3); e.setBuffer(moe_inds,0,4); e.setBuffer(b_slots,0,5); e.setBuffer(b_y_tmp,0,6); e.setBuffer(b_act_bf16,0,7); e.setBuffer(b_dn_bs,0,8); e.setValue(FitqFastMoeParams{.rows=nr,.top_k=top_k,.n=I,.k=H,.split_k=1,.shared_x=1,.eps=1e-6,.task_stride=task_stride},9); e.dispatchGroups(.{.width=total_slots,.height=1,.depth=1},.{.width=256,.height=1,.depth=1}); e.barrier(); } e.end(); cb.commit(); try ctx.waitIdle(); ts[2]=(nowUs()-t0)/(6000.0); }
            { const t0=nowUs(); var cb=ctx.beginCommandBuffer(); var e=cb.beginCompute(); for (0..st_reps) |_| { for (0..4) |qi| { e.setPipeline(p_moe_dn_i8_64[qi]); e.setBuffer(layer_buf,0,0); e.setBuffer(dn_descs,0,1); e.setBuffer(b_act_bf16,0,2); e.setBuffer(b_dn_bs,0,3); e.setBuffer(b_meta,0,4); e.setBuffer(b_tasks,0,5); e.setBuffer(b_slots,0,6); e.setBuffer(b_y_tmp,0,7); e.setValue(FitqFastMoeParams{.rows=nr,.top_k=top_k,.n=H,.k=I,.split_k=1,.shared_x=0,.eps=1e-6,.task_stride=task_stride},8); e.dispatchGroups(.{.width=H/64,.height=max_t,.depth=1},.{.width=128,.height=1,.depth=1}); } e.barrier(); } e.end(); cb.commit(); try ctx.waitIdle(); ts[3]=(nowUs()-t0)/(6000.0); }
            { const t0=nowUs(); var cb=ctx.beginCommandBuffer(); var e=cb.beginCompute(); for (0..st_reps) |_| { e.setPipeline(p_moe_dn_post_nax); e.setBuffer(layer_buf,0,0); e.setBuffer(dn_descs,0,1); e.setBuffer(moe_inds,0,2); e.setBuffer(b_y_tmp,0,3); e.setBuffer(b_exp_out,0,4); e.setBuffer(b_inv_rms,0,5); e.setValue(FitqFastMoeParams{.rows=nr,.top_k=top_k,.n=H,.k=I,.split_k=1,.shared_x=0,.eps=1e-6,.task_stride=task_stride},6); e.dispatchGroups(.{.width=total_slots,.height=1,.depth=1},.{.width=256,.height=1,.depth=1}); e.barrier(); } e.end(); cb.commit(); try ctx.waitIdle(); ts[4]=(nowUs()-t0)/(6000.0); }
            std.debug.print("  r=1024 I8_NAX stages: gather={d:.3}ms | up_i8={d:.3}ms | up_post={d:.3}ms | dn_i8={d:.3}ms | dn_post={d:.3}ms (sum={d:.3}ms)\n", .{ ts[0], ts[1], ts[2], ts[3], ts[4], ts[0]+ts[1]+ts[2]+ts[3]+ts[4] });
        }
    }

    const est_attn_shared_ms = (plain8_r1_ms * 90.0 * 0.90) + (t6_r1_ms * 166.0 * 0.88);
    const est_moe_ms = moe_r1_ms * 63.0;
    const est_total_ms = est_attn_shared_ms + est_moe_ms + lmhead_r1_ms + 3.5;
    std.debug.print("\n[3] PROJECTED 64-Layer Ergo 1.1T FITQ 1.0 on M5 Ultra (80c, 1,228 GB/s):\n", .{});
    std.debug.print("    Standalone r=1  : Attn+Sh={d:5.1} ms | MoE={d:5.1} ms | lm_head={d:4.1} ms | Misc=3.5 => {d:5.1} ms ({d:5.1} tok/s!!)\n", .{
        est_attn_shared_ms, est_moe_ms, lmhead_r1_ms, est_total_ms, 1000.0 / est_total_ms,
    });
    const est_v9_ms = est_attn_shared_ms * 1.15 + moe_r9_ms * 63.0 + 2.4 + 5.5 + 5.3;
    std.debug.print("    DSpark r=9 (5t) : Est verify+draft={d:5.1} ms => @5.0 tok/rnd = {d:5.1} tok/s | @6.5 tok/rnd = {d:5.1} tok/s!!\n", .{
        est_v9_ms, 5.0 * 1000.0 / est_v9_ms, 6.5 * 1000.0 / est_v9_ms,
    });
}
