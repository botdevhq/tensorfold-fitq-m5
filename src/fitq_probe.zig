//! FITQ 1.0 v4 Shootout + Ergo-dspark FITQ Unit Tests
const std = @import("std");
const shaders = @import("shaders");
const mtl = @import("metal4.zig");
const fitq = @import("fitq.zig");
const dspark = @import("ergo_dspark.zig");

const P3Params = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    split_k: u32,
    code_id: u32,
    unit: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};
const FitqFastRhtParams = extern struct {
    rows: u32, dim: u32, has_sign: u32, apply_relu2: u32, add_res: u32, split_k: u32, code_id: u32, unit: f32,
};
const FitqDenseParams = extern struct {
    rows: u32, n: u32, k: u32, w: u32, code_id: u32, split_k: u32, unit: f32, rot_out: u32,
};
const DsparkEmbedParams = extern struct {
    rows: u32, hidden: u32, embed_dtype: u32, pad: u32 = 0,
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
fn bufBytes(b: mtl.Buffer) []u8 {
    return b.ptr[0..b.len];
}

pub fn main() !void {
    const a = std.heap.page_allocator;
    var ctx = try mtl.Context.init(256);
    defer ctx.deinit();
    if (ctx.has_metal4) ctx.api = .metal4_device;
    std.debug.print("\n=== FITQ v4 Shootout + Ergo-dspark FITQ Unit Tests ({s}, m4={}) ===\n", .{
        ctx.deviceName(), ctx.isMetal4(),
    });

    // =========================================================================
    // [0] Ergo-dspark FITQ Parity Tests (packFitqPlain8ToQk4Into + embed_int8row)
    // =========================================================================
    {
        const lib_ds = try ctx.compileSourceM4(shaders.ergo_dspark, .precise);
        defer lib_ds.deinit();
        const p_emb = try ctx.makePipeline(lib_ds, "ergo_dspark_embed_int8row");
        defer p_emb.deinit();

        const vocab: usize = 64;
        const H: usize = 1024;
        const nrows: usize = 8;
        const b_tok = try ctx.allocBuffer(nrows * 4); defer b_tok.deinit();
        const b_ew = try ctx.allocBuffer(vocab * H); defer b_ew.deinit();
        const b_es = try ctx.allocBuffer(vocab * 2); defer b_es.deinit();
        const b_eo = try ctx.allocBuffer(nrows * H * 2); defer b_eo.deinit();
        ctx.commitResidency();
        fillRng(101, bufBytes(b_ew));
        fillF16Scales(102, b_es.slice(u16, vocab));
        const toks = b_tok.slice(u32, nrows);
        for (0..nrows) |i| toks[i] = @intCast((i * 7 + 3) % vocab);

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_emb);
        enc.setBuffer(b_tok, 0, 0);
        enc.setBuffer(b_ew, 0, 1);
        enc.setBuffer(b_es, 0, 2);
        enc.setBuffer(b_eo, 0, 3);
        enc.setValue(DsparkEmbedParams{ .rows = nrows, .hidden = H, .embed_dtype = 0 }, 4);
        enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = nrows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();

        const ew = bufBytes(b_ew);
        const es = b_es.slice(f16, vocab);
        const eo = b_eo.slice(u16, nrows * H);
        var max_err: f32 = 0;
        for (0..nrows) |r| {
            const t = toks[r];
            const sc: f32 = @floatCast(es[t]);
            for (0..H) |c| {
                const ref = f32ToBf16(@as(f32, @floatFromInt(@as(i32, ew[t * H + c]) - 128)) * sc);
                const diff = @abs(bf16ToF32(eo[r * H + c]) - bf16ToF32(ref));
                if (diff > max_err) max_err = diff;
            }
        }
        std.debug.print("[UNIT 1] ergo_dspark_embed_int8row: max_err={e:.3} ({s})\n", .{ max_err, if (max_err == 0) "BIT-EXACT PASS" else "FAIL" });
        if (max_err != 0) return error.EmbedParityFailed;

        // Test packFitqPlain8ToQk4Into vs fitq.unrotateCpu!
        const N: usize = 64;
        const K: usize = 2048;
        const b_lmw = try ctx.allocBuffer(N * K); defer b_lmw.deinit();
        const b_lms = try ctx.allocBuffer(N * 2); defer b_lms.deinit();
        const b_si = try ctx.allocBuffer(K / 8); defer b_si.deinit();
        const b_qk = try ctx.allocBuffer(1024 * 1024); defer b_qk.deinit();
        fillRng(201, bufBytes(b_lmw));
        fillF16Scales(202, b_lms.slice(u16, N));
        fillRng(203, bufBytes(b_si));

        const lm_mat = fitq.FitqMatrix{
            .weights = b_lmw.view(0),
            .s_row = b_lms.view(0),
            .sign_in = b_si.view(0),
            .out_signs = null,
            .n = N,
            .k = K,
            .w_words = 0,
            .code_id = 7,
            .unit = 1.0,
            .rot_in = 1024,
            .rot_out = 1,
            .is_plain8 = true,
        };
        var qoff: usize = 0;
        const qkm = dspark.packFitqPlain8ToQk4Into(b_qk, &qoff, lm_mat);
        _ = qkm;

        // Compute exact reference unrotated weights via fitq.unrotateCpu
        const wt_f32 = try a.alloc(f32, N * K); defer a.free(wt_f32);
        const lmw = bufBytes(b_lmw);
        const lms = b_lms.slice(f16, N);
        for (0..N) |r| {
            const sr: f32 = @floatCast(lms[r]);
            for (0..K) |c| wt_f32[r * K + c] = @as(f32, @floatFromInt(@as(i32, lmw[r * K + c]) - 128)) * sr;
        }
        const si_unpacked = try a.alloc(u8, K); defer a.free(si_unpacked);
        const sib = bufBytes(b_si);
        for (0..K) |c| si_unpacked[c] = (sib[c >> 3] >> @as(u3, @truncate(c & 7))) & 1;
        const w_unrot = try fitq.unrotateCpu(a, wt_f32, N, K, si_unpacked, 1024, null, 1);
        defer a.free(w_unrot);

        // Dequantize QK4 and compare!
        const qbytes = bufBytes(b_qk);
        const groups = K / 64;
        const qk_block_bytes = 32 * 32 + 32 * 4;
        var sq_err: f64 = 0;
        var sq_ref: f64 = 0;
        for (0..(N / 32)) |tile| {
            for (0..groups) |g| {
                const blk = qbytes[(tile * groups + g) * qk_block_bytes ..];
                for (0..32) |c| {
                    const row = tile * 32 + c;
                    const word = std.mem.readInt(u32, blk[1024 + c * 4 ..][0..4], .little);
                    const sf: f32 = bf16ToF32(@as(u16, @truncate(word)));
                    const bf: f32 = bf16ToF32(@as(u16, @truncate(word >> 16)));
                    for (0..32) |bi| {
                        const byte = blk[c * 32 + bi];
                        const q0: f32 = @floatFromInt(byte & 0x0F);
                        const q1: f32 = @floatFromInt(byte >> 4);
                        const v0 = bf + sf * q0;
                        const v1 = bf + sf * q1;
                        const r0 = w_unrot[row * K + g * 64 + bi * 2];
                        const r1 = w_unrot[row * K + g * 64 + bi * 2 + 1];
                        const d0 = v0 - r0;
                        const d1 = v1 - r1;
                        sq_err += @as(f64, d0) * d0 + @as(f64, d1) * d1;
                        sq_ref += @as(f64, r0) * r0 + @as(f64, r1) * r1;
                    }
                }
            }
        }
        const rel_rms = @sqrt(sq_err / sq_ref);
        std.debug.print("[UNIT 2] packFitqPlain8ToQk4Into vs fitq.unrotateCpu: rel_rms={d:.4} ({s})\n", .{
            rel_rms, if (rel_rms < 0.12) "PASS" else "FAIL",
        });
        if (rel_rms >= 0.12) return error.DsparkLmHeadParityFailed;
    }

    // =========================================================================
    // Compile probe3 + fitq_fast
    // =========================================================================
    const lib_p3 = try ctx.compileSourceVersion(shaders.fitq_probe, .precise, 4, 1, true);
    defer lib_p3.deinit();
    const lib_ff = try ctx.compileSourceVersion(shaders.fitq_fast, .precise, 4, 1, true);
    defer lib_ff.deinit();

    const p_rht_in_f32 = try ctx.makePipeline(lib_ff, "fitq_fast_rht_in_1024_f32"); defer p_rht_in_f32.deinit();
    const p_rht_in_bf16 = try ctx.makePipeline(lib_ff, "fitq_fast_rht_in_1024_bf16"); defer p_rht_in_bf16.deinit();
    const p_dense_red = try ctx.makePipeline(lib_ff, "fitq_fast_dense_reduce_rht_out"); defer p_dense_red.deinit();
    const p_ff_p8_n128 = try ctx.makePipeline(lib_ff, "fitq_fast_plain8_nax128_f32"); defer p_ff_p8_n128.deinit();
    const p_ff_t6_n128 = try ctx.makePipeline(lib_ff, "fitq_fast_packed_nax128_t6"); defer p_ff_t6_n128.deinit();
    const p_ff_t3_n128 = try ctx.makePipeline(lib_ff, "fitq_fast_packed_nax128_t3"); defer p_ff_t3_n128.deinit();
    const p_ff_p8_lm9 = try ctx.makePipeline(lib_ff, "fitq_fast_plain8_nax16_bf16"); defer p_ff_p8_lm9.deinit();

    const p_p8_mr = [_]mtl.Pipeline{
        try ctx.makePipeline(lib_p3, "p3_plain8_mr_sk_r1"),
        try ctx.makePipeline(lib_p3, "p3_plain8_mr_sk_r4"),
        try ctx.makePipeline(lib_p3, "p3_plain8_mr_sk_r8"),
        try ctx.makePipeline(lib_p3, "p3_plain8_mr_sk_r9"),
        try ctx.makePipeline(lib_p3, "p3_plain8_mr_sk_r16"),
    };
    const p_p8_lm_r9 = try ctx.makePipeline(lib_p3, "p3_plain8_lm_r9"); defer p_p8_lm_r9.deinit();
    const p_p8_n16_lit = try ctx.makePipeline(lib_p3, "p3_plain8_nax16_sk_lit"); defer p_p8_n16_lit.deinit();
    const p_t6_mr = [_]mtl.Pipeline{
        try ctx.makePipeline(lib_p3, "p3_t6_mr_sk_r4"),
        try ctx.makePipeline(lib_p3, "p3_t6_mr_sk_r8"),
        try ctx.makePipeline(lib_p3, "p3_t6_mr_sk_r9"),
    };
    const p_t6_n16_lit = try ctx.makePipeline(lib_p3, "p3_t6_nax16_sk_lit"); defer p_t6_n16_lit.deinit();
    const p_q_i8 = try ctx.makePipeline(lib_p3, "p3_quant_f32_to_i8_row"); defer p_q_i8.deinit();
    const p_p8_i8_n64 = try ctx.makePipeline(lib_p3, "p3_plain8_i8_nax128_n64"); defer p_p8_i8_n64.deinit();
    const p_p8_i8_n128 = try ctx.makePipeline(lib_p3, "p3_plain8_i8_nax128_n128"); defer p_p8_i8_n128.deinit();
    const p_t6_i8_n64 = try ctx.makePipeline(lib_p3, "p3_t6_i8_nax128_n64"); defer p_t6_i8_n64.deinit();
    const p_t6_i8_n128 = try ctx.makePipeline(lib_p3, "p3_t6_i8_nax128_n128"); defer p_t6_i8_n128.deinit();
    const p_t3_i8_n64 = try ctx.makePipeline(lib_p3, "p3_t3_i8_nax128_n64"); defer p_t3_i8_n64.deinit();
    const p_t3_i8_n128 = try ctx.makePipeline(lib_p3, "p3_t3_i8_nax128_n128"); defer p_t3_i8_n128.deinit();

    // Allocate workspace for N=10240, K=8192, max_rows=1024
    const N: u32 = 10240;
    const K: u32 = 8192;
    const max_r: u32 = 1024;
    const b_xin = try ctx.allocBuffer((max_r + 128) * K * 2); defer b_xin.deinit();
    const b_xf = try ctx.allocBuffer((max_r + 128) * K * 4); defer b_xf.deinit();
    const b_xb = try ctx.allocBuffer((max_r + 128) * K * 2); defer b_xb.deinit();
    const b_xi8 = try ctx.allocBuffer((max_r + 128) * K); defer b_xi8.deinit();
    const b_xsc = try ctx.allocBuffer((max_r + 128) * 4); defer b_xsc.deinit();
    const b_xsi8 = try ctx.allocBuffer((max_r + 128) * 4); defer b_xsi8.deinit();
    const b_bs = try ctx.allocBuffer((max_r + 128) * 16 * 4); defer b_bs.deinit();
    const b_sin = try ctx.allocBuffer(K / 8); defer b_sin.deinit();
    const b_sout = try ctx.allocBuffer(N / 8); defer b_sout.deinit();
    const b_sr = try ctx.allocBuffer(N * 2); defer b_sr.deinit();
    const b_w_p8 = try ctx.allocBuffer(@as(usize, N) * K); defer b_w_p8.deinit();
    const b_w_t6 = try ctx.allocBuffer(@as(usize, N / 16) * (K / 16) * 48 * 4); defer b_w_t6.deinit();
    const b_w_t3 = try ctx.allocBuffer(@as(usize, N / 16) * (K / 16) * 24 * 4); defer b_w_t3.deinit();
    const b_part = try ctx.allocBuffer(16 * 8 * @as(usize, N) * 4); defer b_part.deinit();
    const b_yref = try ctx.allocBuffer(@as(usize, max_r) * N * 4); defer b_yref.deinit();
    const b_yout = try ctx.allocBuffer(@as(usize, max_r) * N * 4); defer b_yout.deinit();
    const b_yb = try ctx.allocBuffer(@as(usize, max_r) * N * 2); defer b_yb.deinit();

    ctx.commitResidency();
    fillBf16(1, b_xin.slice(u16, (max_r + 128) * K), 0.01);
    fillRng(2, bufBytes(b_sin));
    fillRng(3, bufBytes(b_sout));
    fillF16Scales(4, b_sr.slice(u16, N));
    fillRng(5, bufBytes(b_w_p8));
    fillRng(6, bufBytes(b_w_t6));
    fillRng(7, bufBytes(b_w_t3));

    // Pre-rotate X_rot (F32 + BF16 + INT8) for 1024 rows!
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_rht_in_f32);
        enc.setBuffer(b_xin, 0, 0); enc.setBuffer(b_sin, 0, 1); enc.setBuffer(b_xf, 0, 2); enc.setBuffer(b_xb, 0, 3); enc.setBuffer(b_bs, 0, 4);
        enc.setValue(FitqFastRhtParams{ .rows = max_r, .dim = K, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
        enc.dispatchGroups(.{ .width = K / 1024, .height = max_r, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_rht_in_bf16);
        enc.setBuffer(b_xin, 0, 0); enc.setBuffer(b_sin, 0, 1); enc.setBuffer(b_xf, 0, 2); enc.setBuffer(b_xb, 0, 3); enc.setBuffer(b_bs, 0, 4);
        enc.setValue(FitqFastRhtParams{ .rows = max_r, .dim = K, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
        enc.dispatchGroups(.{ .width = K / 1024, .height = max_r, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        enc.setPipeline(p_q_i8);
        enc.setBuffer(b_xf, 0, 0); enc.setBuffer(b_xi8, 0, 1); enc.setBuffer(b_xsc, 0, 2); enc.setBuffer(b_xsi8, 0, 3);
        enc.setValue(P3Params{ .rows = max_r, .n = N, .k = K, .split_k = 1, .code_id = 7, .unit = 1.0 }, 4);
        enc.dispatchGroups(.{ .width = max_r, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end(); cb.commit(); try ctx.waitIdle();
    }

    // =========================================================================
    // [1] plain8 [10240 x 8192] r=1, 4, 8, 9, 16 shootout!
    // =========================================================================
    std.debug.print("\n[1] plain8 [10240 x 8192] (83.9 MB) Multi-Row Shootout:\n", .{});
    const p8_rows = [_]u32{ 1, 4, 8, 9, 16 };
    const reps: usize = 24;
    for (p8_rows, 0..) |nr, ri| {
        const sks = [_]u32{ 1, 2, 4 };
        for (sks) |sk| {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (0..4) |_| {
                enc.setPipeline(p_p8_mr[ri]);
                enc.setBuffer(b_w_p8, 0, 0); enc.setBuffer(b_xf, 0, 1); enc.setBuffer(b_part, 0, 2);
                enc.setValue(P3Params{ .rows = nr, .n = N, .k = K, .split_k = sk, .code_id = 7, .unit = 1.0 }, 3);
                enc.dispatchGroups(.{ .width = N / 4, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_dense_red);
                enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_sout, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqFastRhtParams{ .rows = K / 1024, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = sk, .code_id = 7, .unit = 1.0 }, 5);
                enc.dispatchGroups(.{ .width = N / 128, .height = nr, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();

            // warmup
        { var wcb = ctx.beginCommandBuffer(); var we = wcb.beginCompute(); we.setPipeline(p_p8_i8_n64); we.setBuffer(b_w_p8,0,0); we.setBuffer(b_sr,0,1); we.setBuffer(b_xi8,0,2); we.setBuffer(b_xsc,0,3); we.setBuffer(b_yout,0,4); we.setValue(P3Params{.rows=256,.n=N,.k=K,.split_k=1,.code_id=7,.unit=1.0},5); we.dispatchGroups(.{.width=N/64,.height=2,.depth=1},.{.width=128,.height=1,.depth=1}); we.end(); wcb.commit(); try ctx.waitIdle(); }
        const t0 = nowUs();
            cb = ctx.beginCommandBuffer();
            enc = cb.beginCompute();
            for (0..reps) |_| {
                enc.setPipeline(p_p8_mr[ri]);
                enc.setBuffer(b_w_p8, 0, 0); enc.setBuffer(b_xf, 0, 1); enc.setBuffer(b_part, 0, 2);
                enc.setValue(P3Params{ .rows = nr, .n = N, .k = K, .split_k = sk, .code_id = 7, .unit = 1.0 }, 3);
                enc.dispatchGroups(.{ .width = N / 4, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_dense_red);
                enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_sout, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqFastRhtParams{ .rows = K / 1024, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = sk, .code_id = 7, .unit = 1.0 }, 5);
                enc.dispatchGroups(.{ .width = N / 128, .height = nr, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            const gbps = (@as(f64, N) * K) / (ms * 1e6);
            std.debug.print("  plain8 r={d:<2} MR_SK(sk={d}): {d:6.3} ms ({d:6.1} GB/s)\n", .{ nr, sk, ms, gbps });
        }
        if (nr >= 4) {
            for ([_]u32{ 4, 8 }) |sk| {
                // warmup
        { var wcb = ctx.beginCommandBuffer(); var we = wcb.beginCompute(); we.setPipeline(p_p8_i8_n64); we.setBuffer(b_w_p8,0,0); we.setBuffer(b_sr,0,1); we.setBuffer(b_xi8,0,2); we.setBuffer(b_xsc,0,3); we.setBuffer(b_yout,0,4); we.setValue(P3Params{.rows=256,.n=N,.k=K,.split_k=1,.code_id=7,.unit=1.0},5); we.dispatchGroups(.{.width=N/64,.height=2,.depth=1},.{.width=128,.height=1,.depth=1}); we.end(); wcb.commit(); try ctx.waitIdle(); }
        const t0 = nowUs();
                var cb = ctx.beginCommandBuffer();
                var enc = cb.beginCompute();
                for (0..reps) |_| {
                    enc.setPipeline(p_p8_n16_lit);
                    enc.setBuffer(b_w_p8, 0, 0); enc.setBuffer(b_xb, 0, 1); enc.setBuffer(b_part, 0, 2);
                    enc.setValue(P3Params{ .rows = nr, .n = N, .k = K, .split_k = sk, .code_id = 7, .unit = 1.0 }, 3);
                    enc.dispatchGroups(.{ .width = N / 64, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                    enc.setPipeline(p_dense_red);
                    enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_sout, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yb, 0, 4);
                    enc.setValue(FitqFastRhtParams{ .rows = K / 1024, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = sk, .code_id = 7, .unit = 1.0 }, 5);
                    enc.dispatchGroups(.{ .width = N / 128, .height = nr, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();
                }
                enc.end(); cb.commit(); try ctx.waitIdle();
                const ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
                const gbps = (@as(f64, N) * K) / (ms * 1e6);
                std.debug.print("  plain8 r={d:<2} NAX16_LIT(sk={d}): {d:6.3} ms ({d:6.1} GB/s)\n", .{ nr, sk, ms, gbps });
            }
        }
    }

    // =========================================================================
    // [2] packed t6 [10240 x 8192] (62.9 MB) r=4, 8, 9 shootout!
    // =========================================================================
    std.debug.print("\n[2] packed t6 [10240 x 8192] (62.9 MB) Multi-Row Shootout:\n", .{});
    for ([_]u32{ 4, 8, 9 }, 0..) |nr, ri| {
        for ([_]u32{ 4, 8 }) |sk| {
            // warmup
        { var wcb = ctx.beginCommandBuffer(); var we = wcb.beginCompute(); we.setPipeline(p_p8_i8_n64); we.setBuffer(b_w_p8,0,0); we.setBuffer(b_sr,0,1); we.setBuffer(b_xi8,0,2); we.setBuffer(b_xsc,0,3); we.setBuffer(b_yout,0,4); we.setValue(P3Params{.rows=256,.n=N,.k=K,.split_k=1,.code_id=7,.unit=1.0},5); we.dispatchGroups(.{.width=N/64,.height=2,.depth=1},.{.width=128,.height=1,.depth=1}); we.end(); wcb.commit(); try ctx.waitIdle(); }
        const t0 = nowUs();
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (0..reps) |_| {
                enc.setPipeline(p_t6_mr[ri]);
                enc.setBuffer(b_w_t6, 0, 0); enc.setBuffer(b_xf, 0, 1); enc.setBuffer(b_part, 0, 2);
                enc.setValue(P3Params{ .rows = nr, .n = N, .k = K, .split_k = sk, .code_id = 6, .unit = 0.01 }, 3);
                enc.dispatchGroups(.{ .width = N / 128, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_dense_red);
                enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_sout, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqFastRhtParams{ .rows = K / 1024, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = sk, .code_id = 6, .unit = 0.01 }, 5);
                enc.dispatchGroups(.{ .width = N / 128, .height = nr, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            const gbps = (@as(f64, N / 16) * (K / 16) * 48 * 4) / (ms * 1e6);
            std.debug.print("  t6     r={d:<2} ROW16_MR(sk={d}): {d:6.3} ms ({d:6.1} GB/s)\n", .{ nr, sk, ms, gbps });
        }
        for ([_]u32{ 4, 8 }) |sk| {
            // warmup
        { var wcb = ctx.beginCommandBuffer(); var we = wcb.beginCompute(); we.setPipeline(p_p8_i8_n64); we.setBuffer(b_w_p8,0,0); we.setBuffer(b_sr,0,1); we.setBuffer(b_xi8,0,2); we.setBuffer(b_xsc,0,3); we.setBuffer(b_yout,0,4); we.setValue(P3Params{.rows=256,.n=N,.k=K,.split_k=1,.code_id=7,.unit=1.0},5); we.dispatchGroups(.{.width=N/64,.height=2,.depth=1},.{.width=128,.height=1,.depth=1}); we.end(); wcb.commit(); try ctx.waitIdle(); }
        const t0 = nowUs();
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (0..reps) |_| {
                enc.setPipeline(p_t6_n16_lit);
                enc.setBuffer(b_w_t6, 0, 0); enc.setBuffer(b_xb, 0, 1); enc.setBuffer(b_part, 0, 2);
                enc.setValue(P3Params{ .rows = nr, .n = N, .k = K, .split_k = sk, .code_id = 6, .unit = 0.01 }, 3);
                enc.dispatchGroups(.{ .width = N / 64, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(p_dense_red);
                enc.setBuffer(b_part, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_sout, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqFastRhtParams{ .rows = K / 1024, .dim = N, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = sk, .code_id = 6, .unit = 0.01 }, 5);
                enc.dispatchGroups(.{ .width = N / 128, .height = nr, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms = (nowUs() - t0) / (1000.0 * @as(f64, reps));
            const gbps = (@as(f64, N / 16) * (K / 16) * 48 * 4) / (ms * 1e6);
            std.debug.print("  t6     r={d:<2} NAX16_LIT(sk={d}): {d:6.3} ms ({d:6.1} GB/s)\n", .{ nr, sk, ms, gbps });
        }
    }

    // =========================================================================
    // [3] INT8 x INT8 -> INT32 M5 NAX Prefill Rocket Booster vs BF16 x INT8!
    // =========================================================================
    std.debug.print("\n[3] Apple M5 NAX INT8xINT8->INT32 vs BF16xINT8->FP32 [10240 x 8192]:\n", .{});
    const pr: u32 = 256;
    const cases = .{
        .{ "plain8", @as(u32, 7), b_w_p8, p_ff_p8_n128, p_p8_i8_n64, p_p8_i8_n128 },
        .{ "t6    ", @as(u32, 6), b_w_t6, p_ff_t6_n128, p_t6_i8_n64, p_t6_i8_n128 },
        .{ "t3    ", @as(u32, 2), b_w_t3, p_ff_t3_n128, p_t3_i8_n64, p_t3_i8_n128 },
    };
    inline for (cases) |cs| {
        const name = cs[0];
        const cid = cs[1];
        const bw = cs[2];
        const p_bf16 = cs[3];
        const p_i8_64 = cs[4];
        const p_i8_128 = cs[5];
        const w_words: u32 = if (cid == 2) 24 else if (cid == 6) 48 else 0;
        const unit: f32 = if (cid == 7) 1.0 else 0.01;

        {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_bf16);
            if (cid == 7) {
                enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xb, 0, 2); enc.setBuffer(b_yref, 0, 3); enc.setBuffer(b_yb, 0, 4);
                enc.setValue(FitqDenseParams{ .rows = pr, .n = N, .k = K, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = 128 }, 5);
            } else {
                enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xb, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yref, 0, 4);
                enc.setValue(FitqDenseParams{ .rows = pr, .n = N, .k = K, .w = w_words, .code_id = cid, .split_k = 1, .unit = unit, .rot_out = 128 }, 5);
            }
            enc.dispatchGroups(.{ .width = N / 64, .height = pr / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end(); cb.commit(); try ctx.waitIdle();
        }
        {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_i8_64);
            if (cid == 7) {
                enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xi8, 0, 2); enc.setBuffer(b_xsc, 0, 3); enc.setBuffer(b_yout, 0, 4);
                enc.setValue(P3Params{ .rows = pr, .n = N, .k = K, .split_k = 1, .code_id = 7, .unit = 1.0 }, 5);
            } else {
                enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xi8, 0, 2); enc.setBuffer(b_xsc, 0, 3); enc.setBuffer(b_xsi8, 0, 4); enc.setBuffer(b_yout, 0, 5);
                enc.setValue(P3Params{ .rows = pr, .n = N, .k = K, .split_k = 1, .code_id = cid, .unit = unit }, 6);
            }
            enc.dispatchGroups(.{ .width = N / 64, .height = pr / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end(); cb.commit(); try ctx.waitIdle();
        }
        const yr = b_yref.slice(f32, @as(usize, pr) * N);
        const yo = b_yout.slice(f32, @as(usize, pr) * N);
        var se: f64 = 0; var sr2: f64 = 0;
        for (0..(@as(usize, pr) * N)) |i| {
            const d = yo[i] - yr[i];
            se += @as(f64, d) * d;
            sr2 += @as(f64, yr[i]) * yr[i];
        }
        const rrms = @sqrt(se / sr2);

        for ([_]u32{ 256, 1024 }) |nr| {
            const preps: usize = if (nr == 256) 24 else 12;
            const flops: f64 = 2.0 * @as(f64, @floatFromInt(nr)) * N * K;

            // warmup
        { var wcb = ctx.beginCommandBuffer(); var we = wcb.beginCompute(); we.setPipeline(p_p8_i8_n64); we.setBuffer(b_w_p8,0,0); we.setBuffer(b_sr,0,1); we.setBuffer(b_xi8,0,2); we.setBuffer(b_xsc,0,3); we.setBuffer(b_yout,0,4); we.setValue(P3Params{.rows=256,.n=N,.k=K,.split_k=1,.code_id=7,.unit=1.0},5); we.dispatchGroups(.{.width=N/64,.height=2,.depth=1},.{.width=128,.height=1,.depth=1}); we.end(); wcb.commit(); try ctx.waitIdle(); }
        const t0 = nowUs();
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            for (0..preps) |_| {
                enc.setPipeline(p_bf16);
                if (cid == 7) {
                    enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xb, 0, 2); enc.setBuffer(b_yref, 0, 3); enc.setBuffer(b_yb, 0, 4);
                    enc.setValue(FitqDenseParams{ .rows = nr, .n = N, .k = K, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = 128 }, 5);
                } else {
                    enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xb, 0, 2); enc.setBuffer(b_bs, 0, 3); enc.setBuffer(b_yref, 0, 4);
                    enc.setValue(FitqDenseParams{ .rows = nr, .n = N, .k = K, .w = w_words, .code_id = cid, .split_k = 1, .unit = unit, .rot_out = 128 }, 5);
                }
                enc.dispatchGroups(.{ .width = N / 64, .height = nr / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms_bf = (nowUs() - t0) / (1000.0 * @as(f64, @floatFromInt(preps)));

            const t1 = nowUs();
            cb = ctx.beginCommandBuffer();
            enc = cb.beginCompute();
            for (0..preps) |_| {
                enc.setPipeline(p_i8_64);
                if (cid == 7) {
                    enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xi8, 0, 2); enc.setBuffer(b_xsc, 0, 3); enc.setBuffer(b_yout, 0, 4);
                    enc.setValue(P3Params{ .rows = nr, .n = N, .k = K, .split_k = 1, .code_id = 7, .unit = 1.0 }, 5);
                } else {
                    enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xi8, 0, 2); enc.setBuffer(b_xsc, 0, 3); enc.setBuffer(b_xsi8, 0, 4); enc.setBuffer(b_yout, 0, 5);
                    enc.setValue(P3Params{ .rows = nr, .n = N, .k = K, .split_k = 1, .code_id = cid, .unit = unit }, 6);
                }
                enc.dispatchGroups(.{ .width = N / 64, .height = nr / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms_i8_64 = (nowUs() - t1) / (1000.0 * @as(f64, @floatFromInt(preps)));

            const t2 = nowUs();
            cb = ctx.beginCommandBuffer();
            enc = cb.beginCompute();
            for (0..preps) |_| {
                enc.setPipeline(p_i8_128);
                if (cid == 7) {
                    enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xi8, 0, 2); enc.setBuffer(b_xsc, 0, 3); enc.setBuffer(b_yout, 0, 4);
                    enc.setValue(P3Params{ .rows = nr, .n = N, .k = K, .split_k = 1, .code_id = 7, .unit = 1.0 }, 5);
                } else {
                    enc.setBuffer(bw, 0, 0); enc.setBuffer(b_sr, 0, 1); enc.setBuffer(b_xi8, 0, 2); enc.setBuffer(b_xsc, 0, 3); enc.setBuffer(b_xsi8, 0, 4); enc.setBuffer(b_yout, 0, 5);
                    enc.setValue(P3Params{ .rows = nr, .n = N, .k = K, .split_k = 1, .code_id = cid, .unit = unit }, 6);
                }
                enc.dispatchGroups(.{ .width = N / 128, .height = nr / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end(); cb.commit(); try ctx.waitIdle();
            const ms_i8_128 = (nowUs() - t2) / (1000.0 * @as(f64, @floatFromInt(preps)));

            std.debug.print("  {s} r={d:<4} (i8 rel_rms={e:.2}): BF16={d:5.3}ms ({d:5.1} TF) | I8_n64={d:5.3}ms ({d:5.1} TOPS) | I8_n128={d:5.3}ms ({d:5.1} TOPS)\n", .{
                name, nr, rrms,
                ms_bf, flops / (ms_bf * 1e9),
                ms_i8_64, flops / (ms_i8_64 * 1e9),
                ms_i8_128, flops / (ms_i8_128 * 1e9),
            });
        }
    }

    // Also benchmark lm_head [262144 x 8192] r=9: plain8_lm_r9 vs plain8_nax16_bf16!
    {
        const V: u32 = 262144;
        const b_lmw = try ctx.allocBuffer(@as(usize, V) * K); defer b_lmw.deinit();
        const b_lms = try ctx.allocBuffer(@as(usize, V) * 2); defer b_lms.deinit();
        const b_lmy = try ctx.allocBuffer(9 * @as(usize, V) * 2); defer b_lmy.deinit();
        ctx.commitResidency();
        @memset(bufBytes(b_lmw), 0x5A);
        fillF16Scales(100, b_lms.slice(u16, V));
        const lreps: usize = 8;

        // warmup
        { var wcb = ctx.beginCommandBuffer(); var we = wcb.beginCompute(); we.setPipeline(p_p8_i8_n64); we.setBuffer(b_w_p8,0,0); we.setBuffer(b_sr,0,1); we.setBuffer(b_xi8,0,2); we.setBuffer(b_xsc,0,3); we.setBuffer(b_yout,0,4); we.setValue(P3Params{.rows=256,.n=N,.k=K,.split_k=1,.code_id=7,.unit=1.0},5); we.dispatchGroups(.{.width=N/64,.height=2,.depth=1},.{.width=128,.height=1,.depth=1}); we.end(); wcb.commit(); try ctx.waitIdle(); }
        const t0 = nowUs();
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        for (0..lreps) |_| {
            enc.setPipeline(p_ff_p8_lm9);
            enc.setBuffer(b_lmw, 0, 0); enc.setBuffer(b_lms, 0, 1); enc.setBuffer(b_xb, 0, 2); enc.setBuffer(b_yout, 0, 3); enc.setBuffer(b_lmy, 0, 4);
            enc.setValue(FitqDenseParams{ .rows = 9, .n = V, .k = K, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = 1 }, 5);
            enc.dispatchGroups(.{ .width = V / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        }
        enc.end(); cb.commit(); try ctx.waitIdle();
        const ms_nax = (nowUs() - t0) / (1000.0 * @as(f64, lreps));

        const t1 = nowUs();
        cb = ctx.beginCommandBuffer();
        enc = cb.beginCompute();
        for (0..lreps) |_| {
            enc.setPipeline(p_p8_lm_r9);
            enc.setBuffer(b_lmw, 0, 0); enc.setBuffer(b_lms, 0, 1); enc.setBuffer(b_xf, 0, 2); enc.setBuffer(b_lmy, 0, 3);
            enc.setValue(P3Params{ .rows = 9, .n = V, .k = K, .split_k = 1, .code_id = 7, .unit = 1.0 }, 4);
            enc.dispatchGroups(.{ .width = V / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        }
        enc.end(); cb.commit(); try ctx.waitIdle();
        const ms_mr = (nowUs() - t1) / (1000.0 * @as(f64, lreps));

        std.debug.print("\n[4] lm_head [262144 x 8192] (2.15 GB) r=9:\n  NAX16_BF16={d:5.3}ms ({d:6.1} GB/s) | MR_R9_BF16={d:5.3}ms ({d:6.1} GB/s)\n", .{
            ms_nax, (@as(f64, V) * K) / (ms_nax * 1e6),
            ms_mr, (@as(f64, V) * K) / (ms_mr * 1e6),
        });
    }
}
