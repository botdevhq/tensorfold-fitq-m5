//! Amazon-FMR/Ergo-dspark Speculative Drafter (5-layer Qwen3 GQA + Rank-256 Markov Head + Confidence Head)
//! + Prompt-Lookup (PLD) n-gram Copy Hybrid + Exact Lossless Rejection Sampling + Exact KV Rewind.
//!
//! - Quantizes fc + 5 Qwen3 layers to Q8_0 M5 NAX (bfloat x int8_t) in parallel (~3.37 GiB).
//! - Quantizes markov_w2 [262144, 256] to Q8_0 (~71 MiB, fits 100% in M5 Ultra SLC!).
//! - Shares Ergo's tok_embeddings and Q8_0 lm_head (zero extra weight copies).
//! - Greedy neural draft runs all 8 sequential causal Markov + confidence steps in ONE Metal CB (~8.5 ms/round).
//! - Sampled (temperature > 0) draft conditions each Markov step on the actually sampled token for exact Q_i.
//! - Prompt-lookup (PLD) suffix matcher skips neural draft (<2 us) on code edits / repeated spans up to K=15..31.
//! - Verified 100.0% losslessly via target.verifyChain + target.commitKeep (greedy & rejection sampling).
const std = @import("std");
const shaders = @import("shaders");
const mtl = @import("metal4.zig");
const st = @import("safetensors.zig");
const fitq_mod = @import("fitq.zig");
const w_mod = @import("weights.zig");
const model_mod = @import("model.zig");
const ergo_mod = @import("ergo.zig");
const spec_mod = @import("speculate.zig");
const samp_mod = @import("sampler.zig");

const Model = model_mod.Model;
const Q8Matrix = w_mod.Q8Matrix;
const QkMatrix = w_mod.QkMatrix;
const qk_nt = w_mod.qk_nt;
const qk_gs = w_mod.qk_gs;
const qk_codes_per_block = w_mod.qk_codes_per_block;
const qk_block_bytes = w_mod.qk_block_bytes;

const DsparkMat = union(enum) {
    q8: Q8Matrix,
    qk4: QkMatrix,
};
const Buffer = mtl.Buffer;
const BufferRef = mtl.BufferRef;
const Pipeline = mtl.Pipeline;
const nowMs = model_mod.nowMs;

extern "c" fn dispatch_apply_f(
    iterations: usize,
    queue: ?*anyopaque,
    context: ?*anyopaque,
    work: *const fn (?*anyopaque, usize) callconv(.c) void,
) void;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

pub const hidden: u32 = 8192;
pub const intermediate: u32 = 16384;
pub const num_layers: usize = 5;
pub const num_heads: u32 = 64;
pub const num_kv_heads: u32 = 8;
pub const head_dim: u32 = 128;
pub const mask_token: u32 = 4;
pub const block_size: u32 = 8;
pub const draft_slots: u32 = block_size; // 8 (sample_from_anchor=true: rows 0..7 predict d1..d8!)
pub const max_verify_rows: usize = 32; // hard cap matching Ergo logits_buf (32 rows)
pub const window_size: u32 = 4096;
pub const kv_ring_size: u32 = 8192; // 4096-token KV rewind headroom (+80 MiB across 5 layers)
pub const tap_width: u32 = hidden * 5; // 40960
pub const q_width: u32 = num_heads * head_dim; // 8192
pub const kv_width: u32 = num_kv_heads * head_dim; // 1024
pub const qkv_width: u32 = q_width + 2 * kv_width; // 10240
pub const vocab_size: u32 = 262144;
pub const markov_rank: u32 = 256;
pub const eps: f32 = 1e-12;
pub const rope_theta: f64 = 1_000_000.0;

const max_ctx_chunk: u32 = 128;
const sums_stride: u32 = 128;

const keep_seq_all: [max_verify_rows]u32 = blk: {
    var arr: [max_verify_rows]u32 = undefined;
    for (0..max_verify_rows) |i| arr[i] = @intCast(i);
    break :blk arr;
};

const QkParams = extern struct {
    M: i32,
    K: i32,
    N: i32,
    G: i32,
    first_row: i32,
    sums_stride: i32,
    tile_first: u32,
};
const NormParams = extern struct { rows: u32, hidden: u32, sums_stride: u32, eps: f32 };
const MlpActParams = extern struct { rows: u32, inter: u32, sums_stride: u32 };
const RowSumsParams = extern struct { rows: u32, width: u32, sums_stride: u32 };
const DflashPrepParams = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, qkv_stride: u32, is_ctx: u32, base_pos: u32, window: u32, eps: f32 };
const DflashAttnParams = extern struct { block_rows: u32, trained_block: u32, num_heads: u32, num_kv_heads: u32, ctx_begin: u32, ctx_end: u32, window: u32, sums_stride: u32, scale: f32, ring_size: u32 = 0 };
const DsparkEmbedParams = extern struct { rows: u32, hidden: u32, embed_dtype: u32 };
const DsparkMarkovParams = extern struct { vocab: u32, rank: u32, step: u32, hidden: u32, chunks: u32, use_markov: u32, write_logits: u32 = 0, tail_start: u32 = 0, tail_len: u32 = 0, extra_len: u32 = 0 };
const DsparkExtraParams = extern struct { rows: u32, n_extra: u32, hidden: u32, extra_stride: u32 };
const DsparkSampleParams = extern struct {
    vocab: u32,
    step: u32,
    top_k: u32,
    max_cands: u32,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    rand_u: f32,
};
const max_gpu_samp_cands: u32 = 512;
const vocab_tail_start: u32 = 251264;
const vocab_tail_len: u32 = 448;
const max_extra_toks: u32 = 512;

const DsparkLayer = struct {
    input_norm: BufferRef, // BF16 [8192]
    post_norm: BufferRef, // BF16 [8192]
    q_norm: BufferRef, // BF16 [128]
    k_norm: BufferRef, // BF16 [128]
    qkv_proj: DsparkMat, // [10240, 8192] = [Q(8192); K(1024); V(1024)]
    kv_proj: DsparkMat, // [2048, 8192] = slice inside qkv_proj!
    o_proj: DsparkMat, // [8192, 8192]
    gate_up: DsparkMat, // [32768, 8192]
    down_proj: DsparkMat, // [8192, 16384]
    k_ctx: Buffer, // BF16 [kv_ring_size, kv_width]
    v_ctx: Buffer, // BF16 [kv_ring_size, kv_width]
};

pub const DraftResult = struct {
    tokens: [block_size + 1]u32, // tokens[0] = bonus, tokens[1..8] = 8 drafted tokens
    alt_tok: [draft_slots]u32, // distinct top-2 token at each step [0..7]
    conf: [draft_slots]f32, // confidence score for tokens[1..8]
    alt_gap: [draft_slots]f32, // top1_logit - top2_logit at each step [0..7]
    draft_ms: f64,
};

const CorrEntry = struct {
    p2: u32 = 0,
    p1: u32 = 0,
    tok: u32 = 0,
    hits: u8 = 0,
};

const OnlineCorrTable = struct {
    const cap: usize = 2048;
    entries: [cap]CorrEntry = @splat(.{}),

    inline fn slotOf(p2: u32, p1: u32) usize {
        const h = (@as(u64, p2) *% 0x9E3779B97F4A7C15) ^ (@as(u64, p1) *% 0xBF58476D1CE4E5B9);
        return @intCast((h ^ (h >> 32)) & (cap - 1));
    }

    pub fn reset(self: *OnlineCorrTable) void {
        @memset(&self.entries, .{});
    }

    pub fn record(self: *OnlineCorrTable, p2: u32, p1: u32, corr: u32) void {
        if (p2 == 0xFFFFFFFF) return;
        const e = &self.entries[slotOf(p2, p1)];
        if (e.hits == 0) {
            e.* = .{ .p2 = p2, .p1 = p1, .tok = corr, .hits = 1 };
        } else if (e.p2 == p2 and e.p1 == p1) {
            if (e.tok == corr) {
                e.hits = @min(@as(u8, 15), e.hits + 1);
            } else if (e.hits <= 1) {
                e.tok = corr;
                e.hits = 1;
            } else {
                e.hits -= 1;
            }
        } else if (e.hits <= 1) {
            e.* = .{ .p2 = p2, .p1 = p1, .tok = corr, .hits = 1 };
        } else {
            e.hits -= 1;
        }
    }

    pub fn lookup(self: *const OnlineCorrTable, p2: u32, p1: u32) ?struct { tok: u32, hits: u8 } {
        if (p2 == 0xFFFFFFFF) return null;
        const e = self.entries[slotOf(p2, p1)];
        if (e.hits > 0 and e.p2 == p2 and e.p1 == p1) {
            return .{ .tok = e.tok, .hits = e.hits };
        }
        return null;
    }

    pub fn noteOutcome(self: *OnlineCorrTable, p2: u32, p1: u32, tok: u32, accepted: bool) void {
        if (p2 == 0xFFFFFFFF) return;
        const e = &self.entries[slotOf(p2, p1)];
        if (e.hits > 0 and e.p2 == p2 and e.p1 == p1 and e.tok == tok) {
            if (accepted) {
                e.hits = @min(@as(u8, 15), e.hits + 1);
            } else if (e.hits > 0) {
                e.hits -= 1;
            }
        }
    }
};

pub const GenStats = struct {
    tokens_generated: usize = 0,
    rounds: usize = 0,
    draft_tokens_proposed: usize = 0,
    draft_tokens_accepted: usize = 0,
    pld_rounds: usize = 0,
    pld_tokens_accepted: usize = 0,
    draft_ms: f64 = 0.0,
    verify_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
};

pub const ErgoDSpark = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    target: *Model,

    lib_dflash: mtl.Library,
    lib_dspark: mtl.Library,
    p_row_sums: Pipeline,
    p_qk_rope_store: Pipeline,
    p_attn_sums: Pipeline,
    p_embed_bf16: Pipeline,
    p_embed_int8row: Pipeline,
    p_markov_s1: Pipeline,
    p_markov_s2: Pipeline,
    p_lm_head_extra: Pipeline,
    p_sparse_collect: Pipeline,
    p_sparse_sample: Pipeline,

    weights_buf: Buffer,
    fc: DsparkMat, // [8192, 40960]
    lm_head_qk4: ?QkMatrix = null, // optional drafter-only QK4 copy of target lm_head (target stays untouched Q8_0!)
    trunk_qk4: bool = true,
    hidden_norm: BufferRef, // BF16 [8192]
    final_norm: BufferRef, // BF16 [8192]
    markov_w1: BufferRef, // BF16 [262144, 256]
    markov_w2_codes: BufferRef, // i8 [262144, 256]
    markov_w2_scales: BufferRef, // f16 [262144, 8]
    conf_w: BufferRef, // F32 [8448]
    conf_b: BufferRef, // F32 [1]
    layers: [num_layers]DsparkLayer,

    // Context ring + scratch buffers
    ring_buf: Buffer,
    ring_cap: usize,
    ring_head: usize = 0,
    ring_len: usize = 0,
    ctx_begin: usize = 0,
    ctx_end: usize = 0,
    kv_hwm: usize = 0, // monotonic max position written to k_ctx/v_ctx since reset()

    inv_freq_buf: Buffer,
    ctx_h_buf: Buffer,
    ctx_normed_buf: Buffer,
    ctx_sums_buf: Buffer,
    ctx_kv_buf: Buffer,

    tokens_buf: Buffer,
    h_buf: Buffer,
    normed_buf: Buffer,
    sums_buf: Buffer,
    proj_big_buf: Buffer,
    act_buf: Buffer,
    delta_buf: Buffer,
    q_block_buf: Buffer,
    k_block_buf: Buffer,
    v_block_buf: Buffer,
    logits_buf: Buffer, // BF16 [8, 262144]
    chunk_val_buf: Buffer,
    chunk_idx_buf: Buffer,
    draft_toks_buf: Buffer, // u32 [9]
    conf_out_buf: Buffer, // f32 [8]
    draft_max_buf: Buffer, // f32 [8]
    tail_logits_buf: Buffer, // BF16 [8, 448]
    extra_logits_buf: Buffer, // BF16 [8, 512]
    extra_ids_buf: Buffer, // u32 [512]
    samp_cnt_buf: Buffer, // u32 [8]
    samp_ids_buf: Buffer, // u32 [8, 512]
    samp_probs_buf: Buffer, // f32 [8, 512]
    samp_q_buf: Buffer, // f32 [8]

    // Prompt-lookup (PLD / n-gram copy) hybrid state
    suffix: spec_mod.SuffixIndex,
    pld_enabled: bool = true,
    blind_pld_enabled: bool = true,
    pld_min_match: usize = 6,
    pld_min_drafts: usize = 4,
    pld_copy_width: usize = 15,
    pld_max_width: usize = 31,

    all_bufs: std.ArrayList(Buffer) = .empty,
    total_bytes: usize = 0,
    row0_mode: bool = true,
    swap_markov: bool = false,
    use_markov: bool = true,
    // Online renewal-optimal planner state: measured T_verify(k) EMA for k=1..9 and running throughput lambda (tok/ms)
    vocab_cut: u32 = 0, // greedy draft vocab cut (0 = full 262K); ASCII tail + dynamic rare prompt/output tokens always included!
    n_extra: u32 = 0,
    // Online renewal-optimal planner state: measured T_verify(k) EMA for k=1..9, throughput lambda, and online confidence calibration
    t_ver_ema: [12]f32 = .{ 48.8, 69.5, 87.0, 100.5, 113.5, 126.0, 136.5, 146.5, 157.5, 168.0, 178.5, 189.0 },
    t_dr_ema: f32 = 5.3,
    lambda_tok_acc: f32 = 3.0,
    lambda_ms_acc: f32 = 100.0,
    cal_obs_ema: f32 = 6.0,
    cal_pred_ema: f32 = 6.0,
    cal0_obs_ema: f32 = 6.0,
    cal0_pred_ema: f32 = 6.0,
    calt_obs_ema: f32 = 8.0,
    calt_pred_ema: f32 = 8.0,
    cum_floor: f32 = 0.0,
    tree_enabled: bool = true,
    corr_enabled: bool = true,
    tree_diag: bool = false,
    samp_diag: bool = false,
    gpu_samp_enabled: bool = true,
    draft_temp_scale: f32 = 1.0,
    tree_b0_obs_ema: f32 = 1.5,
    tree_b0_pred_ema: f32 = 1.5,
    corr_table: OnlineCorrTable = .{},

    pub fn init(a: std.mem.Allocator, ctx: *mtl.Context, target: *Model, dir: []const u8) !ErgoDSpark {
        var ckpt = try st.Checkpoint.openDir(a, dir);
        defer ckpt.close();

        const lib_dflash = try ctx.compileSource(shaders.dflash, .precise);
        errdefer lib_dflash.deinit();
        const lib_dspark = try ctx.compileSource(shaders.ergo_dspark, .precise);
        errdefer lib_dspark.deinit();

        const pld_mm: usize = if (getenv("DSPARK_PLD_MIN_MATCH")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 6) else 6;
        var suffix = try spec_mod.SuffixIndex.init(a);
        errdefer suffix.deinit();

        var d = ErgoDSpark{
            .a = a,
            .ctx = ctx,
            .target = target,
            .lib_dflash = lib_dflash,
            .lib_dspark = lib_dspark,
            .p_row_sums = try ctx.makePipeline(lib_dflash, "dflash_row_sums"),
            .p_qk_rope_store = try ctx.makePipeline(lib_dflash, "dflash_qk_rope_store"),
            .p_attn_sums = try ctx.makePipeline(lib_dflash, "dflash_attn_sums"),
            .p_embed_bf16 = try ctx.makePipeline(lib_dspark, "ergo_dspark_embed_bf16"),
            .p_embed_int8row = try ctx.makePipeline(lib_dspark, "ergo_dspark_embed_int8row"),
            .p_markov_s1 = try ctx.makePipeline(lib_dspark, "ergo_dspark_markov_stage1"),
            .p_markov_s2 = try ctx.makePipeline(lib_dspark, "ergo_dspark_markov_stage2_conf"),
            .p_lm_head_extra = try ctx.makePipeline(lib_dspark, "ergo_dspark_lm_head_extra"),
            .p_sparse_collect = try ctx.makePipeline(lib_dspark, "ergo_dspark_sparse_collect"),
            .p_sparse_sample = try ctx.makePipeline(lib_dspark, "ergo_dspark_sparse_sample"),
            .weights_buf = undefined,
            .fc = undefined,
            .hidden_norm = undefined,
            .final_norm = undefined,
            .markov_w1 = undefined,
            .markov_w2_codes = undefined,
            .markov_w2_scales = undefined,
            .conf_w = undefined,
            .conf_b = undefined,
            .layers = undefined,
            .ring_buf = undefined,
            .ring_cap = 256,
            .inv_freq_buf = undefined,
            .ctx_h_buf = undefined,
            .ctx_normed_buf = undefined,
            .ctx_sums_buf = undefined,
            .ctx_kv_buf = undefined,
            .tokens_buf = undefined,
            .h_buf = undefined,
            .normed_buf = undefined,
            .sums_buf = undefined,
            .proj_big_buf = undefined,
            .act_buf = undefined,
            .delta_buf = undefined,
            .q_block_buf = undefined,
            .k_block_buf = undefined,
            .v_block_buf = undefined,
            .logits_buf = undefined,
            .chunk_val_buf = undefined,
            .chunk_idx_buf = undefined,
            .draft_toks_buf = undefined,
            .conf_out_buf = undefined,
            .draft_max_buf = undefined,
            .tail_logits_buf = undefined,
            .extra_logits_buf = undefined,
            .extra_ids_buf = undefined,
            .samp_cnt_buf = undefined,
            .samp_ids_buf = undefined,
            .samp_probs_buf = undefined,
            .samp_q_buf = undefined,
            .suffix = suffix,
            .pld_enabled = getenv("DSPARK_NO_PLD") == null,
            .blind_pld_enabled = getenv("DSPARK_NO_BLIND_PLD") == null,
            .pld_min_match = @max(@as(usize, 3), pld_mm),
            .row0_mode = getenv("DSPARK_ROW1") == null,
            .use_markov = getenv("DSPARK_NO_MARKOV") == null,
            .trunk_qk4 = getenv("DSPARK_TRUNK_Q8") == null,
            .vocab_cut = blk: {
                if (getenv("DSPARK_VOCAB_CUT")) |v| {
                    const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0;
                    if (parsed == 0 or parsed >= vocab_tail_start) break :blk 0;
                    break :blk (parsed / 256) * 256;
                }
                break :blk 0;
            },
        };
        // Empirically optimal mixed-precision drafter (100% lossless target verification!):
        //   - fc & attention stay Q8_0 (preserves outlier tap channels & Q/K attention fidelity)
        //   - 5x MLP (gate_up + down_proj, 63% of trunk bytes) & drafter-only full-262K lm_head use M5 NAX QK4
        const use_fc_qk4 = d.trunk_qk4 and (getenv("DSPARK_FC_QK4") != null);
        const use_attn_qk4 = d.trunk_qk4 and (getenv("DSPARK_ATTN_QK4") != null);
        const use_mlp_qk4 = d.trunk_qk4 and (getenv("DSPARK_MLP_Q8") == null);
        const is_fitq_plain8_lm = (target.w.lm_head == .fitq) and target.w.lm_head.fitq.is_plain8 and (target.w.lm_head.fitq.rot_out == 1) and (target.w.lm_head.fitq.rot_in <= 1024);
        const use_lm_qk4 = (getenv("DSPARK_LM_Q8") == null) and (((target.w.lm_head == .q8) and !target.w.lm_head.q8.per_row and !target.w.lm_head.q8.rht512) or is_fitq_plain8_lm);
        d.t_dr_ema = if (use_mlp_qk4 and use_lm_qk4) 5.3 else if (use_lm_qk4) 6.7 else 8.0;
        if (target.w.fitq_store != null) {
            // Seed online renewal planner with measured FITQ 1.0 Metal 4 INT8 NAX M5 Ultra verify latencies (k=1..12) instead of old TFQ curve!
            d.t_ver_ema = .{ 39.8, 50.0, 58.0, 65.5, 72.5, 79.5, 86.0, 92.5, 99.0, 105.5, 112.0, 118.5 };
        }

        var w_bytes: usize = 0;
        w_bytes += matBytes(use_fc_qk4, hidden, tap_width);
        w_bytes += align64(hidden * 2) * 2;
        w_bytes += align64(@as(usize, vocab_size) * markov_rank * 2);
        w_bytes += q8Bytes(vocab_size, markov_rank);
        w_bytes += align64((@as(usize, hidden) + markov_rank) * 4) + 64;
        if (use_lm_qk4) {
            w_bytes += align64(QkMatrix.byteSize(vocab_size, hidden));
        }
        const per_layer_w =
            align64(hidden * 2) * 2 +
            align64(head_dim * 2) * 2 +
            matBytes(use_attn_qk4, qkv_width, hidden) +
            matBytes(use_attn_qk4, hidden, q_width) +
            matBytes(use_mlp_qk4, 2 * intermediate, hidden) +
            matBytes(use_mlp_qk4, hidden, intermediate);
        w_bytes += per_layer_w * num_layers + 4096;

        d.weights_buf = try d.allocBuf(w_bytes);
        var woff: usize = 0;

        const fc_t = try ckpt.get("fc.weight");
        d.fc = packMatSlicesInto(use_fc_qk4, d.weights_buf, &woff, &.{.{ .src = fc_t.asSlice(u16), .n = hidden }}, hidden, tap_width);
        if (use_lm_qk4) {
            if (target.w.lm_head == .q8) {
                d.lm_head_qk4 = packQ8ToQk4Into(d.weights_buf, &woff, target.w.lm_head.q8);
            } else if (target.w.lm_head == .fitq) {
                d.lm_head_qk4 = packFitqPlain8ToQk4Into(d.weights_buf, &woff, target.w.lm_head.fitq);
            }
        }
        d.hidden_norm = copyBytes(d.weights_buf, &woff, (try ckpt.get("hidden_norm.weight")).bytes);
        d.final_norm = copyBytes(d.weights_buf, &woff, (try ckpt.get("norm.weight")).bytes);

        const swap_m = getenv("DSPARK_SWAP_MARKOV") != null;
        const mw1_t = try ckpt.get(if (swap_m) "markov_head.markov_w2.weight" else "markov_head.markov_w1.weight");
        d.markov_w1 = copyBytes(d.weights_buf, &woff, mw1_t.bytes);

        const mw2_t = try ckpt.get(if (swap_m) "markov_head.markov_w1.weight" else "markov_head.markov_w2.weight");
        const q8w2 = packQ8Into(d.weights_buf, &woff, mw2_t, vocab_size, markov_rank);
        d.markov_w2_codes = q8w2.codes;
        d.markov_w2_scales = q8w2.scales;

        d.conf_w = copyAsF32(d.weights_buf, &woff, try ckpt.get("confidence_head.proj.weight"));
        d.conf_b = copyAsF32(d.weights_buf, &woff, try ckpt.get("confidence_head.proj.bias"));

        var kbuf: [128]u8 = undefined;
        for (0..num_layers) |li| {
            const q_t = try getL(&ckpt, &kbuf, li, "self_attn.q_proj.weight");
            const k_t = try getL(&ckpt, &kbuf, li, "self_attn.k_proj.weight");
            const v_t = try getL(&ckpt, &kbuf, li, "self_attn.v_proj.weight");
            const o_t = try getL(&ckpt, &kbuf, li, "self_attn.o_proj.weight");
            const g_t = try getL(&ckpt, &kbuf, li, "mlp.gate_proj.weight");
            const u_t = try getL(&ckpt, &kbuf, li, "mlp.up_proj.weight");
            const dn_t = try getL(&ckpt, &kbuf, li, "mlp.down_proj.weight");

            const qkv = packMatSlicesInto(use_attn_qk4, d.weights_buf, &woff, &.{
                .{ .src = q_t.asSlice(u16), .n = q_width },
                .{ .src = k_t.asSlice(u16), .n = kv_width },
                .{ .src = v_t.asSlice(u16), .n = kv_width },
            }, qkv_width, hidden);
            const kv_sub: DsparkMat = switch (qkv) {
                .q8 => |m| .{ .q8 = .{
                    .codes = m.codes.at(@as(usize, q_width) * hidden),
                    .scales = m.scales.at(@as(usize, q_width) * (hidden / 32) * 2),
                    .n = 2 * kv_width,
                    .k = hidden,
                } },
                .qk4 => |m| .{ .qk4 = .{
                    .ref = m.ref.at((@as(usize, q_width) / qk_nt) * (@as(usize, hidden) / qk_gs) * qk_block_bytes),
                    .n = 2 * kv_width,
                    .k = hidden,
                } },
            };

            d.layers[li] = .{
                .input_norm = copyBytes(d.weights_buf, &woff, (try getL(&ckpt, &kbuf, li, "input_layernorm.weight")).bytes),
                .post_norm = copyBytes(d.weights_buf, &woff, (try getL(&ckpt, &kbuf, li, "post_attention_layernorm.weight")).bytes),
                .q_norm = copyBytes(d.weights_buf, &woff, (try getL(&ckpt, &kbuf, li, "self_attn.q_norm.weight")).bytes),
                .k_norm = copyBytes(d.weights_buf, &woff, (try getL(&ckpt, &kbuf, li, "self_attn.k_norm.weight")).bytes),
                .qkv_proj = qkv,
                .kv_proj = kv_sub,
                .o_proj = packMatSlicesInto(use_attn_qk4, d.weights_buf, &woff, &.{.{ .src = o_t.asSlice(u16), .n = hidden }}, hidden, q_width),
                .gate_up = packMatSlicesInto(use_mlp_qk4, d.weights_buf, &woff, &.{
                    .{ .src = g_t.asSlice(u16), .n = intermediate },
                    .{ .src = u_t.asSlice(u16), .n = intermediate },
                }, 2 * intermediate, hidden),
                .down_proj = packMatSlicesInto(use_mlp_qk4, d.weights_buf, &woff, &.{.{ .src = dn_t.asSlice(u16), .n = hidden }}, hidden, intermediate),
                .k_ctx = try d.allocBuf(@as(usize, kv_ring_size) * kv_width * 2),
                .v_ctx = try d.allocBuf(@as(usize, kv_ring_size) * kv_width * 2),
            };
        }

        // Scratch buffers
        d.ring_buf = try d.allocBuf(d.ring_cap * tap_width * 2);
        d.inv_freq_buf = try d.allocBuf((head_dim / 2) * 4);
        const inv_f = d.inv_freq_buf.slice(f32, head_dim / 2);
        for (0..head_dim / 2) |i| {
            const exp_v = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(head_dim));
            inv_f[i] = @floatCast(std.math.pow(f64, rope_theta, exp_v));
        }

        d.ctx_h_buf = try d.allocBuf(@as(usize, max_ctx_chunk) * hidden * 2);
        d.ctx_normed_buf = try d.allocBuf(@as(usize, max_ctx_chunk) * hidden * 2);
        d.ctx_sums_buf = try d.allocBuf(@as(usize, tap_width / 64) * sums_stride * 4);
        d.ctx_kv_buf = try d.allocBuf(@as(usize, max_ctx_chunk) * 2 * kv_width * 2);

        d.tokens_buf = try d.allocBuf(block_size * 4);
        d.h_buf = try d.allocBuf(@as(usize, block_size) * hidden * 2);
        d.normed_buf = try d.allocBuf(@as(usize, block_size) * hidden * 2);
        d.sums_buf = try d.allocBuf(@as(usize, intermediate / 64) * sums_stride * 4);
        d.proj_big_buf = try d.allocBuf(@as(usize, block_size) * 2 * intermediate * 2);
        d.act_buf = try d.allocBuf(@as(usize, block_size) * intermediate * 2);
        d.delta_buf = try d.allocBuf(@as(usize, block_size) * hidden * 2);
        d.q_block_buf = try d.allocBuf(@as(usize, block_size) * q_width * 2);
        d.k_block_buf = try d.allocBuf(@as(usize, block_size) * kv_width * 2);
        d.v_block_buf = try d.allocBuf(@as(usize, block_size) * kv_width * 2);
        d.logits_buf = try d.allocBuf(@as(usize, draft_slots) * vocab_size * 2);
        d.chunk_val_buf = try d.allocBuf(512 * 4);
        d.chunk_idx_buf = try d.allocBuf(512 * 4);
        d.draft_toks_buf = try d.allocBuf(17 * 4);
        d.conf_out_buf = try d.allocBuf(draft_slots * 4);
        d.draft_max_buf = try d.allocBuf(16 * 4);
        d.tree_enabled = (getenv("DSPARK_NO_TREE") == null);
        d.cum_floor = if (getenv("DSPARK_CUM_FLOOR")) |v| (std.fmt.parseFloat(f32, std.mem.span(v)) catch 0.0) else 0.0;
        d.corr_enabled = (getenv("DSPARK_NO_CORR") == null);
        d.tree_diag = (getenv("DSPARK_TREE_DIAG") != null);
        d.tail_logits_buf = try d.allocBuf(@as(usize, draft_slots) * vocab_tail_len * 2);
        d.extra_logits_buf = try d.allocBuf(@as(usize, draft_slots) * max_extra_toks * 2);
        d.extra_ids_buf = try d.allocBuf(@as(usize, max_extra_toks) * 4);
        d.samp_cnt_buf = try d.allocBuf(@as(usize, draft_slots) * 4);
        d.samp_ids_buf = try d.allocBuf(@as(usize, draft_slots) * max_gpu_samp_cands * 4);
        d.samp_probs_buf = try d.allocBuf(@as(usize, draft_slots) * max_gpu_samp_cands * 4);
        d.samp_q_buf = try d.allocBuf(@as(usize, draft_slots) * 4);
        d.gpu_samp_enabled = (getenv("DSPARK_NO_GPU_SAMP") == null);
        d.samp_diag = (getenv("DSPARK_SAMP_DIAG") != null);
        d.draft_temp_scale = if (getenv("DSPARK_DRAFT_TEMP_SCALE")) |v| std.math.clamp(std.fmt.parseFloat(f32, std.mem.span(v)) catch 1.0, 0.30, 1.50) else 1.0;

        ctx.commitResidency();
        return d;
    }

    pub fn deinit(self: *ErgoDSpark) void {
        self.suffix.deinit();
        for (self.all_bufs.items) |b| self.ctx.freeBuffer(b);
        self.all_bufs.deinit(self.a);
        self.p_row_sums.deinit();
        self.p_qk_rope_store.deinit();
        self.p_attn_sums.deinit();
        self.p_embed_bf16.deinit();
        self.p_embed_int8row.deinit();
        self.p_markov_s1.deinit();
        self.p_markov_s2.deinit();
        self.p_lm_head_extra.deinit();
        self.p_sparse_collect.deinit();
        self.p_sparse_sample.deinit();
        self.lib_dflash.deinit();
        self.lib_dspark.deinit();
    }

    fn allocBuf(self: *ErgoDSpark, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(len);
        try self.all_bufs.append(self.a, b);
        self.total_bytes += b.len;
        return b;
    }

    pub fn reset(self: *ErgoDSpark) void {
        self.ring_head = 0;
        self.ring_len = 0;
        self.ctx_begin = 0;
        self.ctx_end = 0;
        self.kv_hwm = 0;
        self.suffix.reset();
        self.pld_copy_width = @min(@as(usize, 15), self.pld_max_width);
        self.n_extra = 0;
        self.lambda_tok_acc = 3.0;
        self.lambda_ms_acc = 100.0;
        self.cal_obs_ema = 6.0;
        self.cal_pred_ema = 6.0;
        self.cal0_obs_ema = 6.0;
        self.cal0_pred_ema = 6.0;
        self.calt_obs_ema = 8.0;
        self.calt_pred_ema = 8.0;
        self.tree_b0_obs_ema = 1.5;
        self.tree_b0_pred_ema = 1.5;
        self.corr_table.reset();
    }


    fn registerRareToken(self: *ErgoDSpark, tok: u32) void {
        if (self.vocab_cut == 0 or tok < self.vocab_cut or tok >= vocab_size) return;
        if (tok >= vocab_tail_start and tok < vocab_tail_start + vocab_tail_len) return;
        if (self.n_extra >= max_extra_toks) return;
        const ids = self.extra_ids_buf.slice(u32, max_extra_toks);
        for (0..self.n_extra) |i| {
            if (ids[i] == tok) return;
        }
        ids[self.n_extra] = tok;
        self.n_extra += 1;
    }

    fn registerRareTokens(self: *ErgoDSpark, toks: []const u32) void {
        if (self.vocab_cut == 0) return;
        for (toks) |t| self.registerRareToken(t);
    }

    /// Returns true iff ErgoDSpark's 5-layer KV ring is 100% intact for rewinding to `new_pos`
    /// before prefilling `new_tokens` (>= 1) new prompt tokens.
    pub fn canRewind(self: *const ErgoDSpark, new_pos: usize, new_tokens: usize) bool {
        const logical_len = self.ctx_end + self.ring_len;
        if (new_pos == 0 or new_pos > logical_len or new_tokens == 0) return false;
        const need_start = (new_pos + new_tokens + 1) -| window_size;
        return (self.kv_hwm -| kv_ring_size) <= need_start;
    }

    /// Rewind drafter KV state, pending tap backlog, and suffix index to exact prefix `new_pos`.
    pub fn rewind(self: *ErgoDSpark, new_pos: usize, new_tokens: usize) !void {
        if (!self.canRewind(new_pos, new_tokens)) return error.CannotRewind;
        if (new_pos < self.ctx_end) {
            self.ring_head = 0;
            self.ring_len = 0;
            self.ctx_end = new_pos;
        } else {
            // Preserve leading unflushed taps covering [ctx_end .. new_pos)
            self.ring_len = new_pos - self.ctx_end;
        }
        self.ctx_begin = self.kv_hwm -| kv_ring_size;
        self.suffix.truncate(new_pos);
        self.pld_copy_width = @min(@as(usize, 15), self.pld_max_width);
    }

    pub const ErgoDsparkSnapshot = struct {
        ctx_end: usize,
        start: usize,
        len: usize,
        data: []u8,

        pub fn deinit(self: *ErgoDsparkSnapshot, alloc: std.mem.Allocator) void {
            if (self.data.len > 0) alloc.free(self.data);
            self.data = &.{};
        }
    };

    pub fn exportKvSnapshot(self: *ErgoDSpark, alloc: std.mem.Allocator) !ErgoDsparkSnapshot {
        try self.flushBacklog();
        if (self.ctx_end == 0) return error.InvalidSnapshotState;
        const row_bytes: usize = @as(usize, kv_width) * 2;
        const keep_len: usize = @min(self.ctx_end, @min(@as(usize, window_size) + 256, @as(usize, kv_ring_size)));
        const start: usize = self.ctx_end - keep_len;
        const layer_bytes: usize = keep_len * row_bytes;
        const data = try alloc.alloc(u8, num_layers * layer_bytes * 2);
        errdefer alloc.free(data);

        const slot0: usize = start % kv_ring_size;
        const first_n: usize = @min(keep_len, @as(usize, kv_ring_size) - slot0);
        const second_n: usize = keep_len - first_n;
        var off: usize = 0;
        for (0..num_layers) |li| {
            const sk = self.layers[li].k_ctx.ptr;
            @memcpy(data[off..][0 .. first_n * row_bytes], (sk + slot0 * row_bytes)[0 .. first_n * row_bytes]);
            if (second_n > 0) @memcpy(data[off + first_n * row_bytes ..][0 .. second_n * row_bytes], sk[0 .. second_n * row_bytes]);
            off += layer_bytes;
            const sv = self.layers[li].v_ctx.ptr;
            @memcpy(data[off..][0 .. first_n * row_bytes], (sv + slot0 * row_bytes)[0 .. first_n * row_bytes]);
            if (second_n > 0) @memcpy(data[off + first_n * row_bytes ..][0 .. second_n * row_bytes], sv[0 .. second_n * row_bytes]);
            off += layer_bytes;
        }
        return .{ .ctx_end = self.ctx_end, .start = start, .len = keep_len, .data = data };
    }

    pub fn canRestoreKvSnapshot(snap: *const ErgoDsparkSnapshot, target_pos: usize) bool {
        if (target_pos == 0 or target_pos > snap.ctx_end) return false;
        return (target_pos -| window_size) >= snap.start;
    }

    pub fn restoreKvSnapshot(self: *ErgoDSpark, snap: *const ErgoDsparkSnapshot, target_pos: usize, prefix_tokens: []const u32) !bool {
        if (!canRestoreKvSnapshot(snap, target_pos)) return false;
        const row_bytes: usize = @as(usize, kv_width) * 2;
        const layer_bytes: usize = snap.len * row_bytes;
        const copy_len: usize = target_pos - snap.start;
        const slot0: usize = snap.start % kv_ring_size;
        const first_n: usize = @min(copy_len, @as(usize, kv_ring_size) - slot0);
        const second_n: usize = copy_len - first_n;

        var off: usize = 0;
        for (0..num_layers) |li| {
            const dk = self.layers[li].k_ctx.ptr;
            @memcpy((dk + slot0 * row_bytes)[0 .. first_n * row_bytes], snap.data[off..][0 .. first_n * row_bytes]);
            if (second_n > 0) @memcpy(dk[0 .. second_n * row_bytes], snap.data[off + first_n * row_bytes ..][0 .. second_n * row_bytes]);
            off += layer_bytes;
            const dv = self.layers[li].v_ctx.ptr;
            @memcpy((dv + slot0 * row_bytes)[0 .. first_n * row_bytes], snap.data[off..][0 .. first_n * row_bytes]);
            if (second_n > 0) @memcpy(dv[0 .. second_n * row_bytes], snap.data[off + first_n * row_bytes ..][0 .. second_n * row_bytes]);
            off += layer_bytes;
        }
        self.ring_head = 0;
        self.ring_len = 0;
        self.ctx_end = target_pos;
        self.kv_hwm = target_pos;
        self.ctx_begin = target_pos -| kv_ring_size;
        self.pld_copy_width = @min(@as(usize, 15), self.pld_max_width);
        self.n_extra = 0;
        self.suffix.reset();
        try self.suffix.appendSlice(prefix_tokens[0..target_pos]);
        self.registerRareTokens(prefix_tokens[0..target_pos]);
        return true;
    }

    /// Copy `count` contiguous target rows' 5 tapped hidden layers from target.taps_buf into our backlog ring.
    pub fn absorbRange(self: *ErgoDSpark, start_row: usize, count: usize) !void {
        const tb = self.target.taps_buf orelse return error.TapsNotEnabled;
        const layer_stride = self.target.taps_layer_stride;
        const row_bytes: usize = @as(usize, hidden) * 2;
        const tap_row_bytes: usize = @as(usize, tap_width) * 2;

        for (start_row .. start_row + count) |r| {
            if (self.ring_len >= self.ring_cap) {
                try self.flushBacklog();
            }
            const slot = (self.ring_head + self.ring_len) % self.ring_cap;
            const dst = self.ring_buf.ptr + slot * tap_row_bytes;
            for (0..5) |ti| {
                const src = tb.ptr + ti * layer_stride + r * row_bytes;
                @memcpy(dst[ti * row_bytes ..][0..row_bytes], src[0..row_bytes]);
            }
            self.ring_len += 1;
        }
    }

    pub fn absorbContiguous(self: *ErgoDSpark, count: usize) !void {
        const tb = self.target.taps_buf orelse return error.TapsNotEnabled;
        const layer_stride = self.target.taps_layer_stride;
        const row_bytes: usize = @as(usize, hidden) * 2;
        const tap_row_bytes: usize = @as(usize, tap_width) * 2;

        for (0..count) |r| {
            if (self.ring_len >= self.ring_cap) {
                try self.flushBacklog();
            }
            const slot = (self.ring_head + self.ring_len) % self.ring_cap;
            const dst = self.ring_buf.ptr + slot * tap_row_bytes;
            for (0..5) |ti| {
                const src = tb.ptr + ti * layer_stride + r * row_bytes;
                @memcpy(dst[ti * row_bytes ..][0..row_bytes], src[0..row_bytes]);
            }
            self.ring_len += 1;
        }
    }

    pub fn absorbRows(self: *ErgoDSpark, rows: []const u32) !void {
        const tb = self.target.taps_buf orelse return error.TapsNotEnabled;
        const layer_stride = self.target.taps_layer_stride;
        const row_bytes: usize = @as(usize, hidden) * 2;
        const tap_row_bytes: usize = @as(usize, tap_width) * 2;

        for (rows) |r_u32| {
            const r: usize = r_u32;
            if (self.ring_len >= self.ring_cap) {
                try self.flushBacklog();
            }
            const slot = (self.ring_head + self.ring_len) % self.ring_cap;
            const dst = self.ring_buf.ptr + slot * tap_row_bytes;
            for (0..5) |ti| {
                const src = tb.ptr + ti * layer_stride + r * row_bytes;
                @memcpy(dst[ti * row_bytes ..][0..row_bytes], src[0..row_bytes]);
            }
            self.ring_len += 1;
        }
    }

    fn dispatchQk(self: *const ErgoDSpark, enc: *mtl.Encoder, x: BufferRef, w: DsparkMat, sums: BufferRef, y: BufferRef, rows: u32) void {
        switch (w) {
            .q8 => |m| self.target.dispatchQ8(enc, x, m, y, rows, false, false),
            .qk4 => |m| self.dispatchQk4(enc, x, m, sums, y, rows),
        }
    }

    fn dispatchQk4(self: *const ErgoDSpark, enc: *mtl.Encoder, x: BufferRef, w: QkMatrix, sums: BufferRef, y: BufferRef, rows: u32) void {
        if (rows == 1 and model_mod.Model.use_qmv_1) {
            const tiles = w.tiles();
            const g_cnt = w.groups();
            const params = QkParams{
                .M = 1,
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(g_cnt),
                .first_row = 0,
                .sums_stride = @intCast(sums_stride),
                .tile_first = 0,
            };
            const is_sk1 = (tiles >= 1024) or (tiles >= 256 and g_cnt >= 32);
            const is_sk8 = (tiles <= 64 and g_cnt >= 32);
            const pso = if (is_sk1)
                self.target.p.qmv_1
            else if (is_sk8)
                self.target.p.qmv_1_8col
            else
                self.target.p.qmv_1_narrow;
            const threads: usize = if (is_sk1) 32 else if (is_sk8) 256 else 128;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = tiles, .height = 1, .depth = 1 }, .{ .width = threads, .height = 1, .depth = 1 });
            return;
        }
        const total_tiles = w.tiles();
        if (self.target.p.has_tensor_ops) {
            const pso = if (rows <= 16)
                self.target.p.qk_16.?
            else if (rows <= 32)
                self.target.p.qk_32.?
            else if (rows <= 48)
                self.target.p.qk_48.?
            else
                self.target.p.qk_32.?;
            const m_tiles: u32 = if (rows <= 48) 1 else (rows + 31) / 32;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);
            enc.setValue(QkParams{
                .M = @intCast(rows),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(w.groups()),
                .first_row = 0,
                .sums_stride = @intCast(sums_stride),
                .tile_first = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = m_tiles, .height = total_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        var first_row: u32 = 0;
        while (first_row < rows) {
            const rem = rows - first_row;
            const step_rows: u32 = @min(rem, 16);
            const pso = if (step_rows <= 8) self.target.p.qmm_simd_8 else self.target.p.qmm_simd_16;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);
            enc.setValue(QkParams{
                .M = @intCast(step_rows),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(w.groups()),
                .first_row = @intCast(first_row),
                .sums_stride = @intCast(sums_stride),
                .tile_first = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = total_tiles, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            first_row += step_rows;
        }
    }

    fn encodeContextProject(self: *ErgoDSpark, enc: *mtl.Encoder, ring_slot: u32, first_pos: u32, rows: u32) void {
        const tap_ref = self.ring_buf.view(@as(usize, ring_slot) * tap_width * 2);

        enc.setPipeline(self.p_row_sums);
        enc.setRef(tap_ref, 0);
        enc.setBuffer(self.ctx_sums_buf, 0, 1);
        enc.setValue(RowSumsParams{ .rows = rows, .width = tap_width, .sums_stride = sums_stride }, 2);
        enc.dispatchGroups(.{ .width = tap_width / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        self.dispatchQk(enc, tap_ref, self.fc, self.ctx_sums_buf.view(0), self.ctx_h_buf.view(0), rows);
        enc.barrier();

        enc.setPipeline(self.target.p.rms_norm_sums);
        enc.setBuffer(self.ctx_h_buf, 0, 0);
        enc.setRef(self.hidden_norm, 1);
        enc.setBuffer(self.ctx_normed_buf, 0, 2);
        enc.setBuffer(self.ctx_sums_buf, 0, 3);
        enc.setValue(NormParams{ .rows = rows, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        for (0..num_layers) |li| {
            const l = self.layers[li];
            self.dispatchQk(enc, self.ctx_normed_buf.view(0), l.kv_proj, self.ctx_sums_buf.view(0), self.ctx_kv_buf.view(0), rows);
            enc.barrier();

            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.ctx_kv_buf, 0, 0);
            enc.setRef(l.q_norm, 1);
            enc.setRef(l.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4);
            enc.setBuffer(l.k_ctx, 0, 5);
            enc.setBuffer(l.v_ctx, 0, 6);
            enc.setValue(DflashPrepParams{
                .rows = rows,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .qkv_stride = 2 * kv_width,
                .is_ctx = 1,
                .base_pos = first_pos,
                .window = kv_ring_size,
                .eps = eps,
            }, 7);
            enc.dispatchGroups(.{ .width = num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
    }

    pub fn flushBacklog(self: *ErgoDSpark) !void {
        while (self.ring_len > 0) {
            const avail = @min(self.ring_len, self.ring_cap - self.ring_head);
            const n: u32 = @intCast(@min(avail, max_ctx_chunk));
            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            self.encodeContextProject(&enc, @intCast(self.ring_head), @intCast(self.ctx_end), n);
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();

            self.ring_head = (self.ring_head + n) % self.ring_cap;
            self.ring_len -= n;
            self.ctx_end += n;
            self.kv_hwm = @max(self.kv_hwm, self.ctx_end);
            self.ctx_begin = self.kv_hwm -| kv_ring_size;
        }
    }

    const TrunkPlan = struct {
        new_ctx_end: usize,
        new_ctx_begin: usize,
        new_kv_hwm: usize,
        active_slots: usize,
    };

    fn encodeTrunkAndLmHead(self: *ErgoDSpark, enc: *mtl.Encoder, bonus_tok: u32, prune_vocab: bool) !TrunkPlan {
        const toks = self.tokens_buf.slice(u32, block_size);
        toks[0] = bonus_tok;
        for (1..block_size) |i| toks[i] = mask_token;
        self.draft_toks_buf.slice(u32, block_size + 1)[0] = bonus_tok;

        const inline_ctx: u32 = @intCast(self.ring_len);
        const new_ctx_end = self.ctx_end + inline_ctx;
        const new_kv_hwm = @max(self.kv_hwm, new_ctx_end);
        const new_ctx_begin = new_kv_hwm -| kv_ring_size;

        if (inline_ctx > 0) {
            self.encodeContextProject(enc, @intCast(self.ring_head), @intCast(self.ctx_end), inline_ctx);
            self.ring_head = (self.ring_head + inline_ctx) % self.ring_cap;
            self.ring_len = 0;
        }

        // 1. Embed [bonus_tok, mask*7] via target.w.embed -> h_buf [8, 8192] BF16
        if (self.target.w.embed.bits == 8) {
            enc.setPipeline(self.p_embed_int8row);
            enc.setBuffer(self.tokens_buf, 0, 0);
            enc.setRef(self.target.w.embed.codes, 1);
            enc.setRef(self.target.w.embed.scales, 2);
            enc.setBuffer(self.h_buf, 0, 3);
            enc.setValue(DsparkEmbedParams{
                .rows = block_size,
                .hidden = hidden,
                .embed_dtype = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = hidden / 256, .height = block_size, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(self.p_embed_bf16);
            enc.setBuffer(self.tokens_buf, 0, 0);
            enc.setRef(self.target.w.embed.codes, 1);
            enc.setBuffer(self.h_buf, 0, 2);
            enc.setValue(DsparkEmbedParams{
                .rows = block_size,
                .hidden = hidden,
                .embed_dtype = @backingInt(self.target.w.embed.sb_dtype),
            }, 3);
            enc.dispatchGroups(.{ .width = hidden / 256, .height = block_size, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.barrier();

        // Layer 0 input_norm + sums
        enc.setPipeline(self.target.p.rms_norm_sums);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setRef(self.layers[0].input_norm, 1);
        enc.setBuffer(self.normed_buf, 0, 2);
        enc.setBuffer(self.sums_buf, 0, 3);
        enc.setValue(NormParams{ .rows = block_size, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 4);
        enc.dispatchGroups(.{ .width = block_size, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        // 2. Five Qwen3 GQA layers
        for (0..num_layers) |li| {
            const l = self.layers[li];

            self.dispatchQk(enc, self.normed_buf.view(0), l.qkv_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), block_size);
            enc.barrier();

            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(l.q_norm, 1);
            enc.setRef(l.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4);
            enc.setBuffer(self.k_block_buf, 0, 5);
            enc.setBuffer(self.v_block_buf, 0, 6);
            enc.setValue(DflashPrepParams{
                .rows = block_size,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .qkv_stride = qkv_width,
                .is_ctx = 0,
                .base_pos = @intCast(new_ctx_end),
                .window = kv_ring_size,
                .eps = eps,
            }, 7);
            enc.dispatchGroups(.{ .width = num_heads + num_kv_heads, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p_attn_sums);
            enc.setBuffer(self.q_block_buf, 0, 0);
            enc.setBuffer(l.k_ctx, 0, 1);
            enc.setBuffer(l.v_ctx, 0, 2);
            enc.setBuffer(self.k_block_buf, 0, 3);
            enc.setBuffer(self.v_block_buf, 0, 4);
            enc.setBuffer(self.act_buf, 0, 5);
            enc.setBuffer(self.sums_buf, 0, 6);
            enc.setValue(DflashAttnParams{
                .block_rows = block_size,
                .trained_block = if (getenv("DSPARK_BIDIR") != null) block_size else 0,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .ctx_begin = @intCast(new_ctx_begin),
                .ctx_end = @intCast(new_ctx_end),
                .window = window_size,
                .sums_stride = sums_stride,
                .scale = attn_scale,
                .ring_size = kv_ring_size,
            }, 7);
            enc.dispatchGroups(.{ .width = num_heads, .height = block_size, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchQk(enc, self.act_buf.view(0), l.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), block_size);
            enc.barrier();

            enc.setPipeline(self.target.p.add_rms_norm_sums);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setBuffer(self.delta_buf, 0, 1);
            enc.setRef(l.post_norm, 2);
            enc.setBuffer(self.normed_buf, 0, 3);
            enc.setBuffer(self.sums_buf, 0, 4);
            enc.setValue(NormParams{ .rows = block_size, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 5);
            enc.dispatchGroups(.{ .width = block_size, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchQk(enc, self.normed_buf.view(0), l.gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), block_size);
            enc.barrier();

            enc.setPipeline(self.target.p.gu_activate_sums);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setBuffer(self.act_buf, 0, 1);
            enc.setBuffer(self.sums_buf, 0, 2);
            enc.setValue(MlpActParams{ .rows = block_size, .inter = intermediate, .sums_stride = sums_stride }, 3);
            enc.dispatchGroups(.{ .width = intermediate / 64, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchQk(enc, self.act_buf.view(0), l.down_proj, self.sums_buf.view(0), self.delta_buf.view(0), block_size);
            enc.barrier();

            const next_norm = if (li + 1 < num_layers) self.layers[li + 1].input_norm else self.final_norm;
            enc.setPipeline(self.target.p.add_rms_norm_sums);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setBuffer(self.delta_buf, 0, 1);
            enc.setRef(next_norm, 2);
            enc.setBuffer(self.normed_buf, 0, 3);
            enc.setBuffer(self.sums_buf, 0, 4);
            enc.setValue(NormParams{ .rows = block_size, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 5);
            enc.dispatchGroups(.{ .width = block_size, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        // 3. Base logits for draft slots via shared target Q8_0 lm_head
        const head_row_off: usize = if (self.row0_mode) 0 else @as(usize, hidden) * 2;
        const active_slots: u32 = if (self.row0_mode) draft_slots else (block_size - 1);
        if (self.lm_head_qk4) |lm_qk| {
            if (self.row0_mode) {
                if (prune_vocab and self.vocab_cut > 0) {
                    const cut = self.vocab_cut;
                    const lm_head_sub = QkMatrix{ .ref = lm_qk.ref, .n = cut, .k = lm_qk.k };
                    const lm_tail_sub = QkMatrix{
                        .ref = lm_qk.ref.at((@as(usize, vocab_tail_start) / qk_nt) * (@as(usize, hidden) / qk_gs) * qk_block_bytes),
                        .n = vocab_tail_len,
                        .k = lm_qk.k,
                    };
                    self.dispatchQk4(enc, self.normed_buf.view(0), lm_head_sub, self.sums_buf.view(0), self.logits_buf.view(0), active_slots);
                    self.dispatchQk4(enc, self.normed_buf.view(0), lm_tail_sub, self.sums_buf.view(0), self.tail_logits_buf.view(0), active_slots);
                    if (self.n_extra > 0 and self.target.w.lm_head == .q8) {
                        const lm = self.target.w.lm_head.q8;
                        enc.setPipeline(self.p_lm_head_extra);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(lm.codes, 1);
                        enc.setRef(lm.scales, 2);
                        enc.setBuffer(self.extra_ids_buf, 0, 3);
                        enc.setBuffer(self.extra_logits_buf, 0, 4);
                        enc.setValue(DsparkExtraParams{ .rows = active_slots, .n_extra = self.n_extra, .hidden = lm.k, .extra_stride = max_extra_toks }, 5);
                        enc.dispatchGroups(.{ .width = self.n_extra, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    }
                } else {
                    self.dispatchQk4(enc, self.normed_buf.view(0), lm_qk, self.sums_buf.view(0), self.logits_buf.view(0), active_slots);
                }
            } else if (self.target.w.lm_head == .q8) {
                self.target.dispatchQ8(enc, self.normed_buf.view(head_row_off), self.target.w.lm_head.q8, self.logits_buf.view(0), active_slots, false, false);
            } else if (self.target.w.lm_head == .fitq) {
                self.target.dispatchFitqLinear(enc, self.normed_buf.view(head_row_off), self.target.w.lm_head.fitq, self.logits_buf.view(0), active_slots, false);
            } else {
                return error.UnsupportedLmHeadForDspark;
            }
        } else if (self.target.w.lm_head == .q8) {
            const lm = self.target.w.lm_head.q8;
            if (prune_vocab and self.vocab_cut > 0 and !lm.per_row) {
                const cut = self.vocab_cut;
                const lm_head_sub = Q8Matrix{ .codes = lm.codes, .scales = lm.scales, .n = cut, .k = lm.k, .per_row = lm.per_row, .rht512 = lm.rht512 };
                const lm_tail_sub = Q8Matrix{
                    .codes = lm.codes.at(@as(usize, vocab_tail_start) * lm.k),
                    .scales = lm.scales.at(@as(usize, vocab_tail_start) * (lm.k / 32) * 2),
                    .n = vocab_tail_len,
                    .k = lm.k,
                    .per_row = lm.per_row,
                    .rht512 = lm.rht512,
                };
                // Disjoint outputs: dispatch head [0..cut), ASCII tail [251264..251712), and dynamic rare prompt/output tokens CONCURRENTLY!
                self.target.dispatchQ8(enc, self.normed_buf.view(head_row_off), lm_head_sub, self.logits_buf.view(0), active_slots, false, false);
                self.target.dispatchQ8(enc, self.normed_buf.view(head_row_off), lm_tail_sub, self.tail_logits_buf.view(0), active_slots, false, false);
                if (self.n_extra > 0) {
                    enc.setPipeline(self.p_lm_head_extra);
                    enc.setBuffer(self.normed_buf, head_row_off, 0);
                    enc.setRef(lm.codes, 1);
                    enc.setRef(lm.scales, 2);
                    enc.setBuffer(self.extra_ids_buf, 0, 3);
                    enc.setBuffer(self.extra_logits_buf, 0, 4);
                    enc.setValue(DsparkExtraParams{ .rows = active_slots, .n_extra = self.n_extra, .hidden = lm.k, .extra_stride = max_extra_toks }, 5);
                    enc.dispatchGroups(.{ .width = self.n_extra, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                }
            } else {
                self.target.dispatchQ8(enc, self.normed_buf.view(head_row_off), lm, self.logits_buf.view(0), active_slots, false, false);
            }
        } else if (self.target.w.lm_head == .fitq) {
            self.target.dispatchFitqLinear(enc, self.normed_buf.view(head_row_off), self.target.w.lm_head.fitq, self.logits_buf.view(0), active_slots, false);
        } else {
            return error.UnsupportedLmHeadForDspark;
        }
        enc.barrier();

        return .{
            .new_ctx_end = new_ctx_end,
            .new_ctx_begin = new_ctx_begin,
            .new_kv_hwm = new_kv_hwm,
            .active_slots = active_slots,
        };
    }

    fn encodeMarkovStep(self: *ErgoDSpark, enc: *mtl.Encoder, step: usize, write_logits: bool, prune_vocab: bool) void {
        const use_prune = prune_vocab and !write_logits and (self.vocab_cut > 0) and (self.target.w.lm_head == .q8) and !self.target.w.lm_head.q8.per_row;
        const active_vocab: u32 = if (use_prune) self.vocab_cut else vocab_size;
        const vocab_row_bytes: usize = @as(usize, active_vocab) * 2;
        const tail_row_bytes: usize = @as(usize, vocab_tail_len) * 2;
        const extra_row_bytes: usize = @as(usize, max_extra_toks) * 2;
        const h_row_bytes: usize = @as(usize, hidden) * 2;
        const mp = DsparkMarkovParams{
            .vocab = active_vocab,
            .rank = markov_rank,
            .step = @intCast(step),
            .hidden = hidden,
            .chunks = 256,
            .use_markov = if (self.use_markov) 1 else 0,
            .write_logits = if (write_logits) 1 else 0,
            .tail_start = if (use_prune) vocab_tail_start else 0,
            .tail_len = if (use_prune) vocab_tail_len else 0,
            .extra_len = if (use_prune) self.n_extra else 0,
        };
        enc.setPipeline(self.p_markov_s1);
        enc.setBuffer(self.logits_buf, step * vocab_row_bytes, 0);
        enc.setRef(self.markov_w1, 1);
        enc.setRef(self.markov_w2_codes, 2);
        enc.setRef(self.markov_w2_scales, 3);
        enc.setBuffer(self.draft_toks_buf, 0, 4);
        enc.setBuffer(self.chunk_val_buf, 0, 5);
        enc.setBuffer(self.chunk_idx_buf, 0, 6);
        enc.setValue(mp, 7);
        enc.setBuffer(self.tail_logits_buf, step * tail_row_bytes, 8);
        enc.setBuffer(self.extra_logits_buf, step * extra_row_bytes, 9);
        enc.setBuffer(self.extra_ids_buf, 0, 10);
        enc.dispatchGroups(.{ .width = 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const h_slot = if (self.row0_mode) step else (step + 1);
        enc.setPipeline(self.p_markov_s2);
        enc.setBuffer(self.chunk_val_buf, 0, 0);
        enc.setBuffer(self.chunk_idx_buf, 0, 1);
        enc.setBuffer(self.normed_buf, h_slot * h_row_bytes, 2);
        enc.setRef(self.markov_w1, 3);
        enc.setRef(self.conf_w, 4);
        enc.setRef(self.conf_b, 5);
        enc.setBuffer(self.draft_toks_buf, 0, 6);
        enc.setBuffer(self.conf_out_buf, 0, 7);
        enc.setBuffer(self.draft_max_buf, 0, 8);
        enc.setValue(mp, 9);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }

    /// Draft up to 8 greedy tokens following `bonus_tok` in ONE Metal command buffer (~8.5 ms)!
    pub fn propose(self: *ErgoDSpark, bonus_tok: u32) !DraftResult {
        const t0 = nowMs();

        if (self.ring_len > 16 or (self.ring_len > 0 and self.ring_head + self.ring_len > self.ring_cap)) {
            try self.flushBacklog();
        }

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        const plan = try self.encodeTrunkAndLmHead(&enc, bonus_tok, true);
        for (0..plan.active_slots) |step| {
            self.encodeMarkovStep(&enc, step, false, true);
        }
        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        self.ctx_end = plan.new_ctx_end;
        self.kv_hwm = plan.new_kv_hwm;
        self.ctx_begin = plan.new_ctx_begin;

        var res = DraftResult{
            .tokens = undefined,
            .alt_tok = undefined,
            .conf = undefined,
            .alt_gap = undefined,
            .draft_ms = nowMs() - t0,
        };
        const dt = self.draft_toks_buf.slice(u32, 17);
        const mv = self.draft_max_buf.slice(f32, 16);
        @memcpy(&res.tokens, dt[0 .. block_size + 1]);
        @memcpy(&res.alt_tok, dt[9..17]);
        @memcpy(&res.conf, self.conf_out_buf.slice(f32, draft_slots));
        @memcpy(&res.alt_gap, mv[8..16]);
        return res;
    }

    /// Extend Branch B by `extra_steps` Markov steps from `(fork_step, alt_tok)` using the
    /// ALREADY-COMPUTED read-only `logits_buf` & `normed_buf` from `propose()` (~0.18 ms, 0 trunk/lm_head work!).
    fn proposeAltBranch(
        self: *ErgoDSpark,
        fork_step: usize,
        alt_tok: u32,
        extra_steps: usize,
        out_toks: []u32,
        out_confs: []f32,
    ) !f64 {
        if (extra_steps == 0 or !self.use_markov) return 0.0;
        const t0 = nowMs();
        const dt = self.draft_toks_buf.slice(u32, 17);
        dt[fork_step + 1] = alt_tok;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        for (0..extra_steps) |j| {
            self.encodeMarkovStep(&enc, fork_step + 1 + j, false, true);
        }
        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        const cs = self.conf_out_buf.slice(f32, draft_slots);
        for (0..extra_steps) |j| {
            out_toks[j] = dt[fork_step + 2 + j];
            out_confs[j] = cs[fork_step + 1 + j];
        }
        return nowMs() - t0;
    }

    fn updateTreeB0Stats(self: *ErgoDSpark, hit_b: bool, pred_p_b0: f32) void {
        self.tree_b0_obs_ema = 0.88 * self.tree_b0_obs_ema + @as(f32, if (hit_b) 1.0 else 0.0);
        self.tree_b0_pred_ema = 0.88 * self.tree_b0_pred_ema + pred_p_b0;
    }

    /// Single-CB GPU Sampled Neural Draft for temperature > 0:
    /// Runs trunk + lm_head + ALL sequential Markov + GPU sparse-sampling steps in ONE Metal CB (~5.5 ms),
    /// conditioning each step on the actually sampled token and returning exact SparseDist Q_i for 100% lossless
    /// Leviathan/Chen rejection sampling (with automatic CPU fallback if any step exceeds 512 candidates).
    pub fn proposeSampled(
        self: *ErgoDSpark,
        bonus_tok: u32,
        max_d: usize,
        conf_thresh: f32,
        sampling: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
        out_tokens: []u32,
        out_q: []samp_mod.SparseDist,
        out_conf: *[draft_slots]f32,
    ) !struct { n_draft: usize, draft_ms: f64 } {
        const t0 = nowMs();
        if (self.ring_len > 16 or (self.ring_len > 0 and self.ring_head + self.ring_len > self.ring_cap)) {
            try self.flushBacklog();
        }

        var draft_samp = sampling;
        draft_samp.temperature = @max(@as(f32, 1e-4), sampling.temperature * self.draft_temp_scale);

        out_tokens[0] = bonus_tok;
        var built: usize = 0;
        errdefer for (0..built) |i| out_q[i].deinit(self.a);

        if (self.gpu_samp_enabled and max_d > 0) {
            const cnt_s = self.samp_cnt_buf.slice(u32, draft_slots);
            @memset(cnt_s, 0);
            var u_vals: [draft_slots]f32 = undefined;
            for (0..@min(max_d, draft_slots)) |s| u_vals[s] = rng.nextF32();

            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            const plan = try self.encodeTrunkAndLmHead(&enc, bonus_tok, false);
            const limit = @min(max_d, plan.active_slots);
            const vocab_row_bytes: usize = @as(usize, vocab_size) * 2;
            const cand_row_bytes: usize = @as(usize, max_gpu_samp_cands) * 4;
            for (0..limit) |step| {
                self.encodeMarkovStep(&enc, step, true, false);
                const sp = DsparkSampleParams{
                    .vocab = vocab_size,
                    .step = @intCast(step),
                    .top_k = draft_samp.top_k,
                    .max_cands = max_gpu_samp_cands,
                    .temperature = draft_samp.temperature,
                    .top_p = draft_samp.top_p,
                    .min_p = draft_samp.min_p,
                    .rand_u = u_vals[step],
                };
                enc.setPipeline(self.p_sparse_collect);
                enc.setBuffer(self.logits_buf, step * vocab_row_bytes, 0);
                enc.setBuffer(self.draft_max_buf, 0, 1);
                enc.setBuffer(self.samp_cnt_buf, step * 4, 2);
                enc.setBuffer(self.samp_ids_buf, step * cand_row_bytes, 3);
                enc.setBuffer(self.samp_probs_buf, step * cand_row_bytes, 4);
                enc.setValue(sp, 5);
                enc.dispatchGroups(.{ .width = 64, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p_sparse_sample);
                enc.setBuffer(self.samp_cnt_buf, step * 4, 0);
                enc.setBuffer(self.samp_ids_buf, step * cand_row_bytes, 1);
                enc.setBuffer(self.samp_probs_buf, step * cand_row_bytes, 2);
                enc.setBuffer(self.draft_toks_buf, 0, 3);
                enc.setBuffer(self.samp_q_buf, 0, 4);
                enc.setValue(sp, 5);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();

            self.ctx_end = plan.new_ctx_end;
            self.kv_hwm = plan.new_kv_hwm;
            self.ctx_begin = plan.new_ctx_begin;

            const toks_s = self.draft_toks_buf.slice(u32, 17);
            const conf_s = self.conf_out_buf.slice(f32, draft_slots);
            const max_s = self.draft_max_buf.slice(f32, 16);
            @memcpy(out_conf, conf_s);

            var ov_step: ?usize = null;
            for (0..limit) |step| {
                if ((cnt_s[step] & 0x80000000) != 0) {
                    ov_step = step;
                    break;
                }
            }

            if (ov_step == null) {
                const k_ver = self.chooseBayesK(out_conf, limit, conf_thresh);
                const n_draft = k_ver - 1;
                const ids_all = self.samp_ids_buf.slice(u32, @as(usize, draft_slots) * max_gpu_samp_cands);
                const probs_all = self.samp_probs_buf.slice(f32, @as(usize, draft_slots) * max_gpu_samp_cands);
                for (0..n_draft) |step| {
                    out_tokens[step + 1] = toks_s[step + 1];
                    const n_c: usize = cnt_s[step];
                    var dist = samp_mod.SparseDist{};
                    try dist.cands.ensureTotalCapacity(self.a, n_c);
                    const base = step * max_gpu_samp_cands;
                    for (0..n_c) |ci| {
                        dist.cands.appendAssumeCapacity(.{ .id = ids_all[base + ci], .prob = probs_all[base + ci] });
                    }
                    out_q[built] = dist;
                    built += 1;
                }
                return .{ .n_draft = n_draft, .draft_ms = nowMs() - t0 };
            }

            const ov = ov_step.?;
            const ids_all = self.samp_ids_buf.slice(u32, @as(usize, draft_slots) * max_gpu_samp_cands);
            const probs_all = self.samp_probs_buf.slice(f32, @as(usize, draft_slots) * max_gpu_samp_cands);
            for (0..ov) |step| {
                out_tokens[step + 1] = toks_s[step + 1];
                const n_c: usize = cnt_s[step];
                var dist = samp_mod.SparseDist{};
                try dist.cands.ensureTotalCapacity(self.a, n_c);
                const base = step * max_gpu_samp_cands;
                for (0..n_c) |ci| {
                    dist.cands.appendAssumeCapacity(.{ .id = ids_all[base + ci], .prob = probs_all[base + ci] });
                }
                out_q[built] = dist;
                built += 1;
            }
            const logits_all = self.logits_buf.slice(u16, @as(usize, draft_slots) * vocab_size);
            for (ov..limit) |step| {
                if (step > ov) {
                    var cb2 = self.ctx.beginCommandBuffer();
                    var enc2 = cb2.beginCompute();
                    self.encodeMarkovStep(&enc2, step, true, false);
                    enc2.end();
                    cb2.commit();
                    try self.ctx.waitIdle();
                    out_conf[step] = conf_s[step];
                }
                const row_logits = logits_all[step * vocab_size ..][0..vocab_size];
                out_q[built] = try samp_mod.SparseDist.build(self.a, row_logits, toks_s[step + 1], max_s[step], draft_samp);
                const tok = out_q[built].sample(rng);
                out_tokens[step + 1] = tok;
                toks_s[step + 1] = tok;
                built += 1;
            }
            const k_ver = self.chooseBayesK(out_conf, built, conf_thresh);
            const n_draft = k_ver - 1;
            if (n_draft < built) {
                for (n_draft..built) |i| out_q[i].deinit(self.a);
            }
            return .{ .n_draft = n_draft, .draft_ms = nowMs() - t0 };
        }

        // Legacy serial fallback (DSPARK_NO_GPU_SAMP=1 for exact A/B)
        var cb0 = self.ctx.beginCommandBuffer();
        var enc0 = cb0.beginCompute();
        const plan = try self.encodeTrunkAndLmHead(&enc0, bonus_tok, false);
        const limit = @min(max_d, plan.active_slots);
        if (limit > 0) {
            self.encodeMarkovStep(&enc0, 0, true, false);
        }
        enc0.end();
        cb0.commit();
        try self.ctx.waitIdle();

        self.ctx_end = plan.new_ctx_end;
        self.kv_hwm = plan.new_kv_hwm;
        self.ctx_begin = plan.new_ctx_begin;

        const logits_all = self.logits_buf.slice(u16, @as(usize, draft_slots) * vocab_size);
        const toks_s = self.draft_toks_buf.slice(u32, 17);
        const conf_s = self.conf_out_buf.slice(f32, draft_slots);
        const max_s = self.draft_max_buf.slice(f32, 16);

        for (0..limit) |step| {
            if (step > 0) {
                var cb = self.ctx.beginCommandBuffer();
                var enc = cb.beginCompute();
                self.encodeMarkovStep(&enc, step, true, false);
                enc.end();
                cb.commit();
                try self.ctx.waitIdle();
            }
            out_conf[step] = conf_s[step];
            const row_logits = logits_all[step * vocab_size ..][0..vocab_size];
            out_q[built] = try samp_mod.SparseDist.build(self.a, row_logits, toks_s[step + 1], max_s[step], draft_samp);
            const tok = out_q[built].sample(rng);
            out_tokens[step + 1] = tok;
            toks_s[step + 1] = tok;
            built += 1;
        }
        const k_ver = self.chooseBayesK(out_conf, built, conf_thresh);
        const n_draft = k_ver - 1;
        if (n_draft < built) {
            for (n_draft..built) |i| out_q[i].deinit(self.a);
        }
        return .{ .n_draft = n_draft, .draft_ms = nowMs() - t0 };
    }

    /// Renewal-optimal adaptive draft length: maximizes E[tokens(k)] - lambda * (T_draft + T_verify(k))
    /// using online measured per-k verify latency EMA and running sequence throughput lambda (tok/ms).
    fn cal0Factor(self: *const ErgoDSpark) f32 {
        return std.math.clamp(self.cal0_obs_ema / @max(@as(f32, 0.25), self.cal0_pred_ema), 0.75, 1.15);
    }

    fn calTFactor(self: *const ErgoDSpark) f32 {
        return std.math.clamp(self.calt_obs_ema / @max(@as(f32, 0.25), self.calt_pred_ema), 0.75, 1.18);
    }

    fn chooseBayesK(self: *const ErgoDSpark, conf: *const [draft_slots]f32, max_d: usize, conf_thresh: f32) usize {
        const c0 = self.cal0Factor();
        const ct = self.calTFactor();
        if (conf_thresh < 0.0 and self.cum_floor > 0.0) {
            var k_verify: usize = 1;
            var cum_p: f32 = 1.0;
            for (0..max_d) |di| {
                const p_i = std.math.clamp(if (conf[di] >= 0.95) conf[di] else conf[di] * (if (di == 0) c0 else ct), 0.0, 0.995);
                cum_p *= p_i;
                if (cum_p < self.cum_floor) break;
                k_verify += 1;
            }
            return k_verify;
        }
        if (conf_thresh < 0.0) {
            const t_dr: f32 = self.t_dr_ema;
            var best_k: usize = 1;
            var best_tps: f32 = 1.0 / (t_dr + self.t_ver_ema[0]);
            var cum_p: f32 = 1.0;
            var exp_tok: f32 = 1.0;
            for (0..max_d) |di| {
                const raw_p = std.math.clamp(conf[di], 0.02, 0.995);
                // Positive Markov correlation on high-confidence tail slots (>=0.70) prevents artificial collapse on code,
                // while exact raw confidence on step 0 & uncertain slots keeps prose sharp against V1->V2->V3 cost jumps!
                const p_i = if (di >= 1 and raw_p >= 0.70)
                    std.math.clamp(std.math.pow(f32, raw_p, 0.65), 0.02, 0.995)
                else
                    raw_p;
                cum_p *= p_i;
                exp_tok += cum_p;
                const k_cand = di + 2;
                const t_tot = t_dr + self.t_ver_ema[@min(k_cand - 1, self.t_ver_ema.len - 1)];
                const tps = exp_tok / t_tot;
                if (tps > best_tps) {
                    best_tps = tps;
                    best_k = k_cand;
                }
            }
            return best_k;
        }
        var k_verify: usize = 1;
        for (0..max_d) |di| {
            if (conf_thresh > 0.0 and di >= 1 and conf[di] < conf_thresh) break;
            k_verify += 1;
        }
        return k_verify;
    }

    fn updatePlannerStats(self: *ErgoDSpark, k_verify: usize, verify_ms: f64, draft_ms: f64, gained_toks: usize, used_pld: bool, obs_acc: usize, neural_kd: usize, conf: *const [draft_slots]f32) void {
        if (k_verify >= 1 and k_verify <= self.t_ver_ema.len) {
            const vm: f32 = @floatCast(verify_ms);
            if (vm > 10.0 and vm < 500.0) {
                const delta = vm - self.t_ver_ema[k_verify - 1];
                self.t_ver_ema[k_verify - 1] += 0.25 * delta;
                // Propagate residual gently across all k so context-length drift tracks all verify sizes immediately!
                for (&self.t_ver_ema, 0..) |*slot, j| {
                    if (j != k_verify - 1) slot.* = @max(@as(f32, 20.0), slot.* + 0.06 * delta);
                }
            }
        }
        if (!used_pld and draft_ms > 1.0 and draft_ms < 100.0) {
            self.t_dr_ema = 0.8 * self.t_dr_ema + 0.2 * @as(f32, @floatCast(draft_ms));
            if (neural_kd > 0) {
                const obs_n = @min(obs_acc + 1, neural_kd);
                var pred_cs: f32 = 0.0;
                for (0..obs_n) |ci| pred_cs += conf[ci];
                if (pred_cs > 0.05) {
                    self.cal_obs_ema = 0.85 * self.cal_obs_ema + @as(f32, @floatFromInt(obs_acc));
                    self.cal_pred_ema = 0.85 * self.cal_pred_ema + pred_cs;
                }
                self.cal0_obs_ema = 0.88 * self.cal0_obs_ema + @as(f32, if (obs_acc >= 1) 1.0 else 0.0);
                self.cal0_pred_ema = 0.88 * self.cal0_pred_ema + conf[0];
                if (obs_acc >= 1 and neural_kd > 1) {
                    var pred_t: f32 = 0.0;
                    for (1..obs_n) |ci| pred_t += conf[ci];
                    self.calt_obs_ema = 0.88 * self.calt_obs_ema + @as(f32, @floatFromInt(obs_acc - 1));
                    self.calt_pred_ema = 0.88 * self.calt_pred_ema + pred_t;
                }
            }
        }
        // Exponentially decayed throughput window (~20 rounds) so lambda tracks regime shifts (code <-> prose)!
        self.lambda_tok_acc = self.lambda_tok_acc * 0.90 + @as(f32, @floatFromInt(gained_toks));
        self.lambda_ms_acc = self.lambda_ms_acc * 0.90 + @as(f32, @floatCast(verify_ms + draft_ms));
    }

    fn tryProposePld(self: *const ErgoDSpark, pending: u32, max_drafts: usize, out_tokens: []u32) usize {
        if (!self.pld_enabled or max_drafts < self.pld_min_drafts) return 0;
        const prop = self.suffix.propose(pending, @min(self.pld_copy_width, max_drafts));
        if (prop.match_len < self.pld_min_match) return 0;
        const cap_by_match: usize = if (prop.match_len == 3) 8 else if (prop.match_len == 4) 15 else self.pld_copy_width;
        const take = @min(prop.len, @min(max_drafts, cap_by_match));
        if (take < self.pld_min_drafts) return 0;
        out_tokens[0] = pending;
        @memcpy(out_tokens[1 .. 1 + take], prop.tokens[0..take]);
        return take;
    }

    fn updatePldWidth(self: *ErgoDSpark, n_draft: usize, accepted: usize) void {
        if (accepted * 10 >= n_draft * 8 and n_draft == self.pld_copy_width) {
            self.pld_copy_width = @min(self.pld_max_width, self.pld_copy_width * 2 + 1);
        } else if (accepted * 2 < n_draft) {
            self.pld_copy_width = @max(@as(usize, 7), (self.pld_copy_width - 1) / 2);
        }
    }

    fn buildTargetRowDist(self: *const ErgoDSpark, row: usize, sampling: samp_mod.SamplingParams) !samp_mod.SparseDist {
        const vocab = self.target.c.vocab_size;
        const logits_all = self.target.logits_buf.slice(u16, (row + 1) * vocab);
        const row_logits = logits_all[row * vocab ..][0..vocab];
        const greedy = self.target.out_tok_buf.slice(u32, row + 1)[row];
        const max_v = self.target.out_val_buf.slice(f32, row + 1)[row];
        return samp_mod.SparseDist.build(self.a, row_logits, greedy, max_v, sampling);
    }

    /// Prefill prompt suffix `prompt[start_pos..]` into BOTH target and ErgoDSpark context.
    /// If `start_pos == 0`, resets both target and drafter first.
    /// Returns first greedy token (and leaves row 0 logits populated in target for `sampleRow(0)`).
    pub fn prefillFrom(self: *ErgoDSpark, prompt: []const u32, start_pos: usize, chunk_size: u32) !u32 {
        if (start_pos == 0) {
            self.target.reset();
            self.reset();
        }
        const tail = prompt[start_pos..];
        try self.suffix.appendSlice(tail);
        self.registerRareTokens(tail);
        const cap = @min(chunk_size, self.target.max_rows);
        var offset: usize = 0;
        var next_tok: u32 = 0;
        const keep_start: usize = tail.len -| window_size;
        while (offset < tail.len) {
            const n: u32 = @intCast(@min(tail.len - offset, cap));
            const is_last = (offset + n == tail.len);
            next_tok = try self.target.forwardCommitChain(tail[offset..][0..n], is_last, is_last);
            const chunk_end = offset + n;
            if (chunk_end <= keep_start) {
                // Strictly evicted from 4096-token drafter KV window: advance counters without projecting!
                self.ctx_end += n;
                self.kv_hwm = @max(self.kv_hwm, self.ctx_end);
                if (self.ctx_end > window_size) {
                    self.ctx_begin = @max(self.ctx_begin, self.ctx_end - window_size);
                }
            } else if (offset < keep_start) {
                const skip = keep_start - offset;
                self.ctx_end += skip;
                self.kv_hwm = @max(self.kv_hwm, self.ctx_end);
                if (self.ctx_end > window_size) {
                    self.ctx_begin = @max(self.ctx_begin, self.ctx_end - window_size);
                }
                try self.absorbRange(skip, n - skip);
            } else {
                try self.absorbContiguous(n);
            }
            offset += n;
        }
        try self.flushBacklog();
        return next_tok;
    }

    /// Prefill full prompt into BOTH target and ErgoDSpark context, returning first greedy token.
    pub fn prefill(self: *ErgoDSpark, prompt: []const u32, chunk_size: u32) !u32 {
        return self.prefillFrom(prompt, 0, chunk_size);
    }

    /// Lossless greedy speculative generation into a fixed slice (used by ergo-eval).
    pub fn generate(
        self: *ErgoDSpark,
        first_tok: u32,
        max_tokens: usize,
        max_block: usize,
        conf_thresh: f32,
        out_tokens: []u32,
    ) !GenStats {
        var list: std.ArrayList(u32) = .empty;
        defer list.deinit(self.a);
        try list.ensureTotalCapacity(self.a, max_tokens);
        const stats = try self.generateStream(
            first_tok,
            max_tokens,
            max_block,
            conf_thresh,
            false,
            .{},
            null,
            &list,
            null,
            self.a,
            null,
            null,
        );
        const n = @min(out_tokens.len, list.items.len);
        @memcpy(out_tokens[0..n], list.items[0..n]);
        return stats;
    }

    /// Unified lossless speculative generation (greedy OR exact rejection sampling for temp > 0,
    /// PLD n-gram copy hybrid up to K=15..31, EOS, stop-sequence bool callback, and exact KV sync).
    pub fn generateStream(
        self: *ErgoDSpark,
        first_tok: u32,
        max_tokens: usize,
        max_block: usize,
        conf_thresh: f32,
        stop_on_eos: bool,
        sampling: samp_mod.SamplingParams,
        rng: ?*samp_mod.Rng,
        out_list: ?*std.ArrayList(u32),
        committed_out: ?*std.ArrayList(u32),
        alloc: ?std.mem.Allocator,
        on_tok: ?*const fn (?*anyopaque, u32) bool,
        cb_ctx: ?*anyopaque,
    ) !GenStats {
        var stats = GenStats{};
        if (max_tokens == 0) return stats;
        if (stop_on_eos and self.target.c.isEos(first_tok)) return stats;

        const is_sampled = (sampling.temperature > 1e-6) and (rng != null);
        const t_all = nowMs();
        var emitted: usize = 0;
        if (out_list) |ol| try ol.append(alloc.?, first_tok);
        emitted += 1;
        if (on_tok) |f| {
            if (!f(cb_ctx, first_tok)) {
                stats.tokens_generated = emitted;
                stats.total_ms = nowMs() - t_all;
                return stats;
            }
        }

        var pending: u32 = first_tok;
        var prev_committed_tok: u32 = if (self.suffix.history.items.len > 0) self.suffix.history.items[self.suffix.history.items.len - 1] else 0xFFFFFFFF;
        self.registerRareToken(first_tok);
        const max_blk = @max(@as(usize, 2), @min(max_block, block_size + 1));
        var row_tokens: [max_verify_rows]u32 = undefined;
        var tree_parents: [max_verify_rows]i32 = undefined;
        var keep_rows: [max_verify_rows]u32 = undefined;
        var keep_toks: [max_verify_rows]u32 = undefined;
        var diag_tree_rounds: usize = 0;
        var diag_b_hits: usize = 0;
        var diag_b_extra_toks: usize = 0;
        var diag_corr_proposed: usize = 0;
        var diag_corr_hits: usize = 0;
        var diag_s_steps: usize = 0;
        var diag_s_p1: f64 = 0.0;
        var diag_s_q1: f64 = 0.0;
        var diag_s_ovl: f64 = 0.0;

        while (emitted < max_tokens) {
            const rem = max_tokens - emitted;
            const ctx_room: usize = @as(usize, self.target.max_context) -| @as(usize, self.target.pos);
            if (ctx_room == 0) break;

            if (rem == 1 or ctx_room == 1) {
                const tv0 = nowMs();
                const tok = if (is_sampled) blk: {
                    _ = try self.target.stepWithLogits(pending);
                    break :blk try self.target.sampleRow(0, sampling, rng.?);
                } else try self.target.step(pending);
                stats.verify_ms += nowMs() - tv0;
                // Keep drafter, suffix index, and server KV token ledger strictly in sync with target.pos!
                try self.absorbContiguous(1);
                try self.suffix.append(pending);
                if (committed_out) |co| try co.append(alloc.?, pending);
                if (stop_on_eos and self.target.c.isEos(tok)) break;
                if (out_list) |ol| try ol.append(alloc.?, tok);
                emitted += 1;
                if (on_tok) |f| _ = f(cb_ctx, tok);
                break;
            }

            var q_dists: [draft_slots]samp_mod.SparseDist = undefined;
            var q_count: usize = 0;
            defer for (0..q_count) |qi| q_dists[qi].deinit(self.a);

            const max_d_room = @min(rem - 1, ctx_room - 1);
            var n_draft: usize = 0;
            var used_pld = false;
            var use_tree = false;
            var tree_fork_step: usize = 0;
            var tree_p_b0_pred: f32 = 0.0;
            var tree_b_from_corr = false;
            var tree_b_from_pld = false;
            var tree_b_p2: u32 = 0xFFFFFFFF;
            var tree_b_p1: u32 = 0;
            var tree_b0_tok: u32 = 0;
            var this_draft_ms: f64 = 0.0;
            var neural_conf: [draft_slots]f32 = @splat(0.0);
            var neural_k_base: usize = 0;

            // 1. Try O(1) prompt-lookup (PLD / n-gram copy) first (<2 us, skips 5.2 ms neural draft!)
            const pld_max = @min(self.pld_copy_width, @min(max_verify_rows - 1, max_d_room));
            const pld_n = self.tryProposePld(pending, pld_max, &row_tokens);
            if (pld_n > 0) {
                n_draft = pld_n;
                used_pld = true;
                stats.pld_rounds += 1;
            } else if (is_sampled) {
                const sr = try self.proposeSampled(
                    pending,
                    @min(max_blk - 1, max_d_room),
                    conf_thresh,
                    sampling,
                    rng.?,
                    &row_tokens,
                    &q_dists,
                    &neural_conf,
                );
                this_draft_ms = sr.draft_ms;
                stats.draft_ms += sr.draft_ms;
                n_draft = sr.n_draft;
                neural_k_base = sr.n_draft;
                q_count = sr.n_draft;
            } else {
                const dr = try self.propose(pending);
                this_draft_ms = dr.draft_ms;
                stats.draft_ms += dr.draft_ms;
                neural_conf = dr.conf;
                const max_d_lin = @min(max_blk - 1, max_d_room);
                const k_ver = self.chooseBayesK(&dr.conf, max_d_lin, conf_thresh);
                n_draft = k_ver - 1;
                neural_k_base = n_draft;
                @memcpy(row_tokens[0..k_ver], dr.tokens[0..k_ver]);

                // 1b. Long-Context Blind-Zone PLD Assist (pos > 4096): Ergo-dspark's 4K KV window cannot see tokens
                //     earlier than `history.len - window_size`, whereas SuffixIndex indexes all 131,072 tokens!
                //     When a >=4-token suffix match lies strictly in that blind zone and neural step 0 is uncertain,
                //     either extend the agreeing chain or fork a 2-branch Neural + 128K-Memory tree (<=10 rows = 1 KV pass!).
                if (self.pld_enabled and self.blind_pld_enabled and self.suffix.history.items.len > window_size and max_d_room >= 2) {
                    const bz = self.suffix.propose(pending, @min(@as(usize, 12), max_d_room));
                    const in_blind_zone = (bz.match_len >= 4) and (bz.len >= 2) and (bz.match_pos + window_size < self.suffix.history.items.len);
                    if (in_blind_zone) {
                        if (n_draft > 0 and bz.tokens[0] == dr.tokens[1] and bz.len > n_draft and dr.conf[0] < 0.80) {
                            const take = @min(bz.len, @min(@as(usize, 9), max_d_room));
                            row_tokens[0] = pending;
                            @memcpy(row_tokens[1 .. 1 + take], bz.tokens[0..take]);
                            n_draft = take;
                        } else if ((n_draft == 0 or bz.tokens[0] != dr.tokens[1]) and dr.conf[0] < 0.82 and self.tree_enabled and ctx_room >= 4) {
                            const na: usize = @max(@as(usize, 1), @min(n_draft, @as(usize, 4)));
                            const nb: usize = @min(bz.len, @min(@as(usize, 5), ctx_room -| (1 + na)));
                            if (na <= max_d_lin and nb >= 2) {
                                use_tree = true;
                                tree_b_from_pld = true;
                                tree_fork_step = 0;
                                neural_k_base = na;
                                row_tokens[0] = pending;
                                tree_parents[0] = -1;
                                for (0..na) |i| {
                                    row_tokens[1 + i] = dr.tokens[1 + i];
                                    tree_parents[1 + i] = @intCast(i);
                                }
                                const b_start = 1 + na;
                                row_tokens[b_start] = bz.tokens[0];
                                tree_parents[b_start] = 0;
                                for (1..nb) |j| {
                                    row_tokens[b_start + j] = bz.tokens[j];
                                    tree_parents[b_start + j] = @intCast(b_start + j - 1);
                                }
                                n_draft = na + nb;
                            }
                        }
                    }
                }

                // 2. Confidence-Split 2-Branch Mini-Tree: when an early step is uncertain and has a strong top-2 (or correction-table hit),
                // evaluate whether adding a cheap Markov-extended Branch B beats the best linear chain under renewal theory!
                if (!use_tree and self.tree_enabled and conf_thresh < 0.0 and n_draft <= 3 and max_d_lin >= 1 and ctx_room >= 4) {
                    const lambda: f32 = self.lambda_tok_acc / @max(@as(f32, 1.0), self.lambda_ms_acc);
                    const cal0: f32 = self.cal0Factor();
                    const cal_t: f32 = self.calTFactor();
                    const b0_scale: f32 = std.math.clamp(self.tree_b0_obs_ema / @max(@as(f32, 0.3), self.tree_b0_pred_ema), 0.35, 1.35);

                    var p_a: [draft_slots]f32 = undefined;
                    var reach_a: [draft_slots + 1]f32 = undefined;
                    var e_a: [draft_slots + 1]f32 = undefined;
                    reach_a[0] = 1.0;
                    e_a[0] = 1.0;
                    for (0..max_d_lin) |i| {
                        p_a[i] = std.math.clamp(dr.conf[i] * (if (i == 0) cal0 else cal_t), 0.02, 0.995);
                        reach_a[i + 1] = reach_a[i] * p_a[i];
                        e_a[i + 1] = e_a[i] + reach_a[i + 1];
                    }
                    const j_lin = e_a[n_draft] - lambda * (self.t_dr_ema + self.t_ver_ema[@min(n_draft, self.t_ver_ema.len - 1)]);

                    var best_f: usize = 0;
                    var best_score: f32 = 0.0;
                    var best_b0: u32 = 0xFFFFFFFF;
                    var best_pb0: f32 = 0.0;
                    var best_corr = false;
                    var best_p2: u32 = 0xFFFFFFFF;
                    var best_p1: u32 = 0;

                    const f_lim = @min(max_d_lin, @as(usize, 4));
                    for (0..f_lim) |f| {
                        const pf = p_a[f];
                        const p1 = dr.tokens[f];
                        const p2 = if (f == 0) prev_committed_tok else dr.tokens[f - 1];
                        var cand_tok: u32 = dr.alt_tok[f];
                        var from_corr = false;
                        var raw_b0: f32 = @min((1.0 - pf) * 0.85, pf * @exp(-dr.alt_gap[f]));
                        if (self.corr_enabled) {
                            if (self.corr_table.lookup(p2, p1)) |ce| {
                                if (ce.tok != dr.tokens[f + 1]) {
                                    const corr_p: f32 = std.math.clamp((1.0 - pf) * @as(f32, if (ce.hits >= 2) 0.72 else 0.50), 0.05, 0.75);
                                    if (corr_p > raw_b0) {
                                        cand_tok = ce.tok;
                                        raw_b0 = corr_p;
                                        from_corr = true;
                                    }
                                }
                            }
                        }
                        if (cand_tok == 0xFFFFFFFF or cand_tok == dr.tokens[f + 1]) continue;
                        const pb0 = std.math.clamp(raw_b0 * b0_scale, 0.01, (1.0 - pf) * 0.92);
                        const sc = reach_a[f] * pb0;
                        if (sc > best_score) {
                            best_score = sc;
                            best_f = f;
                            best_b0 = cand_tok;
                            best_pb0 = pb0;
                            best_corr = from_corr;
                            best_p2 = p2;
                            best_p1 = p1;
                        }
                    }

                    // Gate: only invoke 0.18 ms Branch-B Markov continuation when expected B0 hit prob >= 0.14
                    if (best_score >= 0.14 and best_b0 != 0xFFFFFFFF) {
                        const max_b_len = @min(@as(usize, 4), @min(draft_slots - best_f, max_d_room - best_f));
                        var b_extra_toks: [4]u32 = undefined;
                        var b_extra_confs: [4]f32 = undefined;
                        const alt_ms = try self.proposeAltBranch(best_f, best_b0, max_b_len - 1, b_extra_toks[0..], b_extra_confs[0..]);
                        this_draft_ms += alt_ms;
                        stats.draft_ms += alt_ms;

                        var e_b: [5]f32 = undefined;
                        e_b[0] = 0.0;
                        e_b[1] = best_score;
                        var cum_b: f32 = best_score;
                        for (1..max_b_len) |j| {
                            const pbj = std.math.clamp(b_extra_confs[j - 1] * cal_t, 0.02, 0.995);
                            cum_b *= pbj;
                            e_b[j + 1] = e_b[j] + cum_b;
                        }

                        var best_j: f32 = j_lin;
                        var best_na: usize = 0;
                        var best_nb: usize = 0;
                        const row_cap = @min(@as(usize, 12), ctx_room);
                        var na: usize = best_f + 1;
                        while (na <= max_d_lin) : (na += 1) {
                            var nb: usize = 1;
                            while (nb <= max_b_len) : (nb += 1) {
                                const tot_rows = 1 + na + nb;
                                if (tot_rows > row_cap) break;
                                const t_tot = self.t_dr_ema + @as(f32, @floatCast(alt_ms)) + self.t_ver_ema[@min(tot_rows - 1, self.t_ver_ema.len - 1)];
                                const j_cand = (e_a[na] + e_b[nb]) - lambda * t_tot;
                                if (j_cand > best_j) {
                                    best_j = j_cand;
                                    best_na = na;
                                    best_nb = nb;
                                }
                            }
                        }

                        if (best_nb > 0) {
                            use_tree = true;
                            diag_tree_rounds += 1;
                            if (best_corr) diag_corr_proposed += 1;
                            tree_fork_step = best_f;
                            tree_p_b0_pred = best_pb0;
                            tree_b_from_corr = best_corr;
                            tree_b_p2 = best_p2;
                            tree_b_p1 = best_p1;
                            tree_b0_tok = best_b0;
                            neural_k_base = best_na;

                            row_tokens[0] = dr.tokens[0];
                            tree_parents[0] = -1;
                            for (0..best_na) |i| {
                                row_tokens[1 + i] = dr.tokens[1 + i];
                                tree_parents[1 + i] = @intCast(i);
                            }
                            const b_start = 1 + best_na;
                            row_tokens[b_start] = best_b0;
                            tree_parents[b_start] = @intCast(best_f);
                            for (1..best_nb) |j| {
                                row_tokens[b_start + j] = b_extra_toks[j - 1];
                                tree_parents[b_start + j] = @intCast(b_start + j - 1);
                            }
                            n_draft = best_na + best_nb;
                        }
                    }
                }

                // Neural->PLD bridge: extend linear neural draft with free 128K PLD copy tokens either when full block ends
                // on a >=5-token suffix match OR when a shorter neural draft hits a >=4-token blind-zone (>4K) recall!
                if (!use_tree and self.pld_enabled and max_d_room > n_draft) {
                    const cur_k = 1 + n_draft;
                    const room_extra = @min(@as(usize, 7), @min(@as(usize, 16) -| cur_k, max_d_room - n_draft));
                    if (room_extra >= 2 and (cur_k + 1 >= max_blk or (self.blind_pld_enabled and self.suffix.history.items.len > window_size and cur_k >= 3))) {
                        const br = self.suffix.proposeAfter(row_tokens[0..cur_k], room_extra);
                        const ok_full = (cur_k + 1 >= max_blk and br.match_len >= 5 and br.len >= 2);
                        const ok_bz = (self.blind_pld_enabled and self.suffix.history.items.len > window_size and cur_k >= 3 and br.match_len >= 4 and br.len >= 2 and (br.match_pos + window_size < self.suffix.history.items.len));
                        if (ok_full or ok_bz) {
                            @memcpy(row_tokens[cur_k .. cur_k + br.len], br.tokens[0..br.len]);
                            n_draft += br.len;
                        }
                    }
                }
            }

            stats.rounds += 1;
            stats.draft_tokens_proposed += n_draft;
            const k_verify = 1 + n_draft;

            const tv0 = nowMs();
            const picks = if (use_tree)
                try self.target.verifyTree(row_tokens[0..k_verify], tree_parents[0..k_verify], true)
            else
                try self.target.verifyChain(row_tokens[0..k_verify]);
            const this_verify_ms = nowMs() - tv0;
            stats.verify_ms += this_verify_ms;

            var accepted: usize = 0;
            var hit_stop = false;
            var next_pending: u32 = pending;
            var rejected_early = false;
            var keep_len: usize = 1;
            var bonus_row: usize = n_draft;
            var tree_b_hit = false;

            if (use_tree) {
                var cur_row: usize = 0;
                keep_rows[0] = 0;
                keep_toks[0] = row_tokens[0];
                keep_len = 1;
                while (true) {
                    var child_a: ?usize = null;
                    var child_b: ?usize = null;
                    for (1..k_verify) |r| {
                        if (tree_parents[r] == @as(i32, @intCast(cur_row))) {
                            if (child_a == null) child_a = r else child_b = r;
                        }
                    }
                    if (child_a == null) {
                        bonus_row = cur_row;
                        break;
                    }
                    const pred = picks[cur_row];
                    var matched: ?usize = null;
                    if (child_a) |ca| {
                        if (row_tokens[ca] == pred) matched = ca;
                    }
                    if (matched == null) {
                        if (child_b) |cb| {
                            if (row_tokens[cb] == pred) matched = cb;
                        }
                    }
                    if (matched) |m| {
                        if (cur_row == tree_fork_step and child_b != null) {
                            const hit_b = (m == child_b.?);
                            if (!tree_b_from_pld) self.updateTreeB0Stats(hit_b, tree_p_b0_pred);
                            if (tree_b_from_corr) self.corr_table.noteOutcome(tree_b_p2, tree_b_p1, tree_b0_tok, hit_b);
                            if (hit_b) {
                                tree_b_hit = true;
                                diag_b_hits += 1;
                                if (tree_b_from_corr) diag_corr_hits += 1;
                            }
                        }
                        if (stop_on_eos and self.target.c.isEos(pred)) {
                            hit_stop = true;
                            break;
                        }
                        if (out_list) |ol| try ol.append(alloc.?, pred);
                        emitted += 1;
                        accepted += 1;
                        keep_rows[keep_len] = @intCast(m);
                        keep_toks[keep_len] = pred;
                        keep_len += 1;
                        cur_row = m;
                        if (on_tok) |f| {
                            if (!f(cb_ctx, pred)) {
                                hit_stop = true;
                                break;
                            }
                        }
                        if (emitted >= max_tokens) {
                            hit_stop = true;
                            break;
                        }
                    } else {
                        rejected_early = true;
                        if (cur_row == tree_fork_step and child_b != null) {
                            if (!tree_b_from_pld) self.updateTreeB0Stats(false, tree_p_b0_pred);
                            if (tree_b_from_corr) self.corr_table.noteOutcome(tree_b_p2, tree_b_p1, tree_b0_tok, false);
                        }
                        if (self.corr_enabled) {
                            const p1 = keep_toks[keep_len - 1];
                            const p2 = if (keep_len >= 2) keep_toks[keep_len - 2] else prev_committed_tok;
                            self.corr_table.record(p2, p1, pred);
                        }
                        if (stop_on_eos and self.target.c.isEos(pred)) {
                            hit_stop = true;
                            break;
                        }
                        if (out_list) |ol| try ol.append(alloc.?, pred);
                        emitted += 1;
                        next_pending = pred;
                        if (on_tok) |f| {
                            if (!f(cb_ctx, pred)) hit_stop = true;
                        }
                        break;
                    }
                }
                if (tree_b_hit and accepted > tree_fork_step) {
                    diag_b_extra_toks += (accepted - tree_fork_step);
                }
            } else {
                for (0..n_draft) |i| {
                    const cand = row_tokens[i + 1];
                    var acc_i = false;
                    var corr: u32 = picks[i];

                    if (!is_sampled) {
                        acc_i = (picks[i] == cand);
                    } else {
                        var p_dist = try self.buildTargetRowDist(i, sampling);
                        defer p_dist.deinit(self.a);
                        const px = p_dist.probOf(cand);
                        if (used_pld) {
                            // Exact Leviathan/Chen rejection sampling with point-mass Q_i(v) = 1[v == cand]
                            acc_i = (px >= 1.0) or (rng.?.nextF32() < px);
                            if (!acc_i) {
                                var q_pt = samp_mod.SparseDist{};
                                defer q_pt.deinit(self.a);
                                try q_pt.cands.append(self.a, .{ .id = cand, .prob = 1.0 });
                                corr = samp_mod.sampleResidual(&p_dist, &q_pt, rng.?);
                            }
                        } else {
                            if (self.samp_diag and p_dist.cands.items.len > 0 and q_dists[i].cands.items.len > 0) {
                                diag_s_steps += 1;
                                diag_s_p1 += p_dist.cands.items[0].prob;
                                diag_s_q1 += q_dists[i].cands.items[0].prob;
                                var ovl: f64 = 0.0;
                                for (p_dist.cands.items) |pc| ovl += @min(pc.prob, q_dists[i].probOf(pc.id));
                                diag_s_ovl += ovl;
                            }
                            const qx = q_dists[i].probOf(cand);
                            acc_i = (qx > 0.0) and (px >= qx or rng.?.nextF32() * qx < px);
                            if (!acc_i) {
                                corr = samp_mod.sampleResidual(&p_dist, &q_dists[i], rng.?);
                            }
                        }
                    }

                    if (acc_i) {
                        if (stop_on_eos and self.target.c.isEos(cand)) {
                            hit_stop = true;
                            break;
                        }
                        if (out_list) |ol| try ol.append(alloc.?, cand);
                        emitted += 1;
                        accepted += 1;
                        if (on_tok) |f| {
                            if (!f(cb_ctx, cand)) {
                                hit_stop = true;
                                break;
                            }
                        }
                        if (emitted >= max_tokens) {
                            hit_stop = true;
                            break;
                        }
                    } else {
                        rejected_early = true;
                        if (!is_sampled and !used_pld and self.corr_enabled) {
                            const p1 = row_tokens[i];
                            const p2 = if (i > 0) row_tokens[i - 1] else prev_committed_tok;
                            self.corr_table.record(p2, p1, corr);
                        }
                        if (stop_on_eos and self.target.c.isEos(corr)) {
                            hit_stop = true;
                            break;
                        }
                        if (out_list) |ol| try ol.append(alloc.?, corr);
                        emitted += 1;
                        next_pending = corr;
                        if (on_tok) |f| {
                            if (!f(cb_ctx, corr)) hit_stop = true;
                        }
                        break;
                    }
                }
                keep_len = 1 + accepted;
                @memcpy(keep_toks[0..keep_len], row_tokens[0..keep_len]);
                bonus_row = n_draft;
            }

            stats.draft_tokens_accepted += accepted;
            if (used_pld) {
                stats.pld_tokens_accepted += accepted;
                self.updatePldWidth(n_draft, accepted);
            }

            // Update renewal-optimal planner EMA with measured verify latency & tokens gained this round
            const gained_this_round: usize = accepted + @as(usize, if (!hit_stop) 1 else 0);
            const obs_a_acc: usize = if (tree_b_hit) tree_fork_step else @min(accepted, neural_k_base);
            self.updatePlannerStats(k_verify, this_verify_ms, this_draft_ms, @max(@as(usize, 1), gained_this_round), used_pld, obs_a_acc, neural_k_base, &neural_conf);

            // Commit EXACT kept prefix (root + accepted drafts) into target KV, drafter ring, suffix, and server ledger
            if (use_tree) {
                try self.target.commitKeep(keep_rows[0..keep_len]);
                try self.absorbRows(keep_rows[0..keep_len]);
            } else {
                try self.target.commitKeep(keep_seq_all[0..keep_len]);
                try self.absorbContiguous(keep_len);
            }
            try self.suffix.appendSlice(keep_toks[0..keep_len]);
            self.registerRareTokens(keep_toks[0..keep_len]);
            prev_committed_tok = keep_toks[keep_len - 1];
            if (rejected_early) self.registerRareToken(next_pending);
            if (committed_out) |co| try co.appendSlice(alloc.?, keep_toks[0..keep_len]);

            if (!hit_stop and !rejected_early and emitted < max_tokens) {
                const bonus = if (is_sampled)
                    try self.target.sampleRow(bonus_row, sampling, rng.?)
                else
                    picks[bonus_row];
                if (stop_on_eos and self.target.c.isEos(bonus)) {
                    hit_stop = true;
                } else {
                    self.registerRareToken(bonus);
                    if (out_list) |ol| try ol.append(alloc.?, bonus);
                    emitted += 1;
                    next_pending = bonus;
                    if (on_tok) |f| {
                        if (!f(cb_ctx, bonus)) hit_stop = true;
                    }
                }
            }

            if (hit_stop or emitted >= max_tokens) break;
            pending = next_pending;
        }

        if (self.samp_diag and diag_s_steps > 0) {
            const dn: f64 = @floatFromInt(diag_s_steps);
            std.debug.print("[samp-diag] beta={d:.2} steps={d} avg_p1={d:.3} avg_q1={d:.3} avg_overlap={d:.3} cal={d:.2}\n", .{
                self.draft_temp_scale, diag_s_steps, diag_s_p1 / dn, diag_s_q1 / dn, diag_s_ovl / dn,
                self.cal_obs_ema / @max(@as(f32, 0.5), self.cal_pred_ema),
            });
        }
        if (self.tree_diag) {
            const b0_s = self.tree_b0_obs_ema / @max(@as(f32, 0.3), self.tree_b0_pred_ema);
            std.debug.print("[tree-diag] rounds={d} tree_rounds={d} b_hits={d} b_extra_toks={d} b0_scale={d:.2} corr_prop={d} corr_hits={d} t_ver=[{d:.1},{d:.1},{d:.1},{d:.1},{d:.1},{d:.1},{d:.1},{d:.1}]\n", .{
                stats.rounds, diag_tree_rounds, diag_b_hits, diag_b_extra_toks, b0_s, diag_corr_proposed, diag_corr_hits,
                self.t_ver_ema[0], self.t_ver_ema[1], self.t_ver_ema[2], self.t_ver_ema[3],
                self.t_ver_ema[4], self.t_ver_ema[5], self.t_ver_ema[6], self.t_ver_ema[7],
            });
        }

        stats.tokens_generated = emitted;
        stats.total_ms = nowMs() - t_all;
        return stats;
    }
};

// Parallel Qk4 & Q8_0 packing helpers (identical to drafter.zig / weights.zig)
const Bf16Src = struct { src: []align(1) const u16, n: usize };
inline fn bf16ToF32(bits: u16) f32 { return @bitCast(@as(u32, bits) << 16); }

fn q8Bytes(n: usize, k: usize) usize {
    return align64(n * k) + align64(n * (k / 32) * 2);
}

const Q8SlicesPackJob = struct { srcs: []const Bf16Src, codes: [*]i8, scales: [*]f16, n: usize, k: usize, chunk: usize };

fn q8SlicesPackWorker(raw_ctx: ?*anyopaque, blk: usize) callconv(.c) void {
    const j: *const Q8SlicesPackJob = @ptrCast(@alignCast(raw_ctx.?));
    const r0 = blk * j.chunk;
    const r1 = @min(r0 + j.chunk, j.n);
    const groups = j.k / 32;
    for (r0..r1) |r| {
        var local_row = r;
        var si: usize = 0;
        while (si < j.srcs.len and local_row >= j.srcs[si].n) : (si += 1) {
            local_row -= j.srcs[si].n;
        }
        const row_src = j.srcs[si].src.ptr + local_row * j.k;
        const cr = j.codes + r * j.k;
        const sr = j.scales + r * groups;
        for (0..groups) |g| {
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            const base = g * 32;
            for (0..32) |i| {
                const v = bf16ToF32(row_src[base + i]);
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            if (amax == 0.0) {
                sr[g] = @as(f16, 0.0);
                @memset(cr[base..][0..32], 0);
            } else {
                const sh: f16 = @floatCast(amax / 127.0);
                const sf: f32 = @floatCast(sh);
                sr[g] = sh;
                const inv: f32 = if (sf > 0.0) 1.0 / sf else 0.0;
                for (0..32) |i| {
                    cr[base + i] = @intFromFloat(std.math.clamp(@round(vals[i] * inv), -127.0, 127.0));
                }
            }
        }
    }
}

fn packQ8SlicesInto(buf: Buffer, off: *usize, srcs: []const Bf16Src, n: usize, k: usize) Q8Matrix {
    const c_start = align64(off.*);
    const c_bytes = align64(n * k);
    const s_start = c_start + c_bytes;
    const s_bytes = align64(n * (k / 32) * 2);
    const codes: [*]i8 = @ptrCast(buf.ptr + c_start);
    const scales: [*]f16 = @ptrCast(@alignCast(buf.ptr + s_start));
    const chunk: usize = 256;
    var job = Q8SlicesPackJob{ .srcs = srcs, .codes = codes, .scales = scales, .n = n, .k = k, .chunk = chunk };
    dispatch_apply_f((n + chunk - 1) / chunk, dispatch_get_global_queue(0, 0), &job, q8SlicesPackWorker);
    off.* = s_start + s_bytes;
    return .{ .codes = buf.view(c_start), .scales = buf.view(s_start), .n = @intCast(n), .k = @intCast(k) };
}

const Q8PackJob = struct { src: []align(1) const u16, codes: [*]i8, scales: [*]f16, n: usize, k: usize, chunk: usize };

fn q8PackWorker(raw_ctx: ?*anyopaque, blk: usize) callconv(.c) void {
    const j: *const Q8PackJob = @ptrCast(@alignCast(raw_ctx.?));
    const r0 = blk * j.chunk;
    const r1 = @min(r0 + j.chunk, j.n);
    const groups = j.k / 32;
    for (r0..r1) |r| {
        const cr = j.codes + r * j.k;
        const sr = j.scales + r * groups;
        for (0..groups) |g| {
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            const base = r * j.k + g * 32;
            for (0..32) |i| {
                const v = bf16ToF32(j.src[base + i]);
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            if (amax == 0.0) {
                sr[g] = @as(f16, 0.0);
                @memset(cr[g * 32 ..][0..32], 0);
            } else {
                const sh: f16 = @floatCast(amax / 127.0);
                const sf: f32 = @floatCast(sh);
                sr[g] = sh;
                const inv: f32 = if (sf > 0.0) 1.0 / sf else 0.0;
                for (0..32) |i| {
                    cr[g * 32 + i] = @intFromFloat(std.math.clamp(@round(vals[i] * inv), -127.0, 127.0));
                }
            }
        }
    }
}

fn packQ8Into(buf: Buffer, off: *usize, t: st.Tensor, n: usize, k: usize) struct { codes: BufferRef, scales: BufferRef } {
    const c_start = align64(off.*);
    const c_bytes = align64(n * k);
    const s_start = c_start + c_bytes;
    const s_bytes = align64(n * (k / 32) * 2);
    const codes: [*]i8 = @ptrCast(buf.ptr + c_start);
    const scales: [*]f16 = @ptrCast(@alignCast(buf.ptr + s_start));
    const chunk: usize = 512;
    var job = Q8PackJob{ .src = t.asSlice(u16), .codes = codes, .scales = scales, .n = n, .k = k, .chunk = chunk };
    dispatch_apply_f((n + chunk - 1) / chunk, dispatch_get_global_queue(0, 0), &job, q8PackWorker);
    off.* = s_start + s_bytes;
    return .{ .codes = buf.view(c_start), .scales = buf.view(s_start) };
}

fn copyAsF32(buf: Buffer, off: *usize, t: st.Tensor) BufferRef {
    const start = align64(off.*);
    const n = t.elemCount();
    const dst: [*]f32 = @ptrCast(@alignCast(buf.ptr + start));
    switch (t.dtype) {
        .f32 => @memcpy(dst[0..n], t.asSlice(f32)),
        .bf16 => {
            const s = t.asSlice(u16);
            for (0..n) |i| dst[i] = bf16ToF32(s[i]);
        },
        else => @memset(dst[0..n], 0.0),
    }
    off.* = start + align64(n * 4);
    return buf.view(start);
}

fn copyBytes(buf: Buffer, off: *usize, src: []const u8) BufferRef {
    const start = align64(off.*);
    @memcpy(buf.ptr[start..][0..src.len], src);
    off.* = start + align64(src.len);
    return buf.view(start);
}

fn align64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

fn getL(ckpt: *const st.Checkpoint, buf: *[128]u8, li: usize, suffix: []const u8) !st.Tensor {
    const k = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return error.NameTooLong;
    return ckpt.get(k);
}

fn matBytes(use_qk4: bool, n: usize, k: usize) usize {
    return if (use_qk4) align64(QkMatrix.byteSize(n, k)) else q8Bytes(n, k);
}

inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

inline fn quantGroup64F32(vals: *const [qk_gs]f32, dst_codes: [*]u8) struct { s: u16, b: u16 } {
    var vmin: f32 = std.math.inf(f32);
    var vmax: f32 = -std.math.inf(f32);
    for (0..qk_gs) |i| {
        const v = vals[i];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    const span = vmax - vmin;
    const scale: f32 = if (span > 1e-12) span / 15.0 else 0.0;
    const s_bf = f32ToBf16(scale);
    const b_bf = f32ToBf16(vmin);
    const s_f = bf16ToF32(s_bf);
    const b_f = bf16ToF32(b_bf);
    const inv_s: f32 = if (s_f > 0.0) 1.0 / s_f else 0.0;
    for (0..32) |bi| {
        const q0: u8 = @intFromFloat(@round(std.math.clamp((vals[bi * 2] - b_f) * inv_s, 0.0, 15.0)));
        const q1: u8 = @intFromFloat(@round(std.math.clamp((vals[bi * 2 + 1] - b_f) * inv_s, 0.0, 15.0)));
        dst_codes[bi] = q0 | (q1 << 4);
    }
    return .{ .s = s_bf, .b = b_bf };
}

const Qk4SlicesPackJob = struct {
    srcs: []const Bf16Src,
    dst: [*]u8,
    groups: usize,
    k: usize,
};

fn qk4SlicesPackWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const j: *const Qk4SlicesPackJob = @ptrCast(@alignCast(raw_ctx.?));
    const tile_dst = j.dst + tile_idx * j.groups * qk_block_bytes;
    const base_row = tile_idx * qk_nt;
    for (0..qk_nt) |c| {
        var lr = base_row + c;
        var si: usize = 0;
        while (si < j.srcs.len and lr >= j.srcs[si].n) : (si += 1) {
            lr -= j.srcs[si].n;
        }
        const src_row = j.srcs[si].src.ptr + lr * j.k;
        for (0..j.groups) |g| {
            var vals: [qk_gs]f32 = undefined;
            const gp = src_row + g * qk_gs;
            for (0..qk_gs) |i| vals[i] = bf16ToF32(gp[i]);
            const blk = tile_dst + g * qk_block_bytes;
            const sb = quantGroup64F32(&vals, blk + c * 32);
            const word: u32 = @as(u32, sb.s) | (@as(u32, sb.b) << 16);
            std.mem.writeInt(u32, blk[qk_codes_per_block + c * 4 ..][0..4], word, .little);
        }
    }
}

fn packQk4SlicesInto(buf: Buffer, off: *usize, srcs: []const Bf16Src, n: usize, k: usize) QkMatrix {
    const start = align64(off.*);
    const size = QkMatrix.byteSize(n, k);
    const tiles = n / qk_nt;
    const groups = k / qk_gs;
    const dst = buf.ptr + start;
    var job = Qk4SlicesPackJob{ .srcs = srcs, .dst = dst, .groups = groups, .k = k };
    dispatch_apply_f(tiles, dispatch_get_global_queue(0, 0), &job, qk4SlicesPackWorker);
    @memset(dst[tiles * groups * qk_block_bytes ..][0..qk_block_bytes], 0);
    off.* = start + align64(size);
    return .{ .ref = buf.view(start), .n = @intCast(n), .k = @intCast(k) };
}

fn packMatSlicesInto(use_qk4: bool, buf: Buffer, off: *usize, srcs: []const Bf16Src, n: usize, k: usize) DsparkMat {
    if (use_qk4) {
        return .{ .qk4 = packQk4SlicesInto(buf, off, srcs, n, k) };
    }
    return .{ .q8 = packQ8SlicesInto(buf, off, srcs, n, k) };
}

const Q8ToQk4PackJob = struct {
    codes: [*]const i8,
    scales: [*]align(1) const f16,
    dst: [*]u8,
    groups: usize,
    k: usize,
};

fn q8ToQk4PackWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const j: *const Q8ToQk4PackJob = @ptrCast(@alignCast(raw_ctx.?));
    const tile_dst = j.dst + tile_idx * j.groups * qk_block_bytes;
    const base_row = tile_idx * qk_nt;
    const g32 = j.k / 32;
    for (0..qk_nt) |c| {
        const r = base_row + c;
        const c_row = j.codes + r * j.k;
        const s_row = j.scales + r * g32;
        for (0..j.groups) |g| {
            var vals: [qk_gs]f32 = undefined;
            const s0: f32 = @floatCast(s_row[2 * g]);
            const s1: f32 = @floatCast(s_row[2 * g + 1]);
            const cp = c_row + g * qk_gs;
            for (0..32) |i| vals[i] = @as(f32, @floatFromInt(cp[i])) * s0;
            for (0..32) |i| vals[32 + i] = @as(f32, @floatFromInt(cp[32 + i])) * s1;
            const blk = tile_dst + g * qk_block_bytes;
            const sb = quantGroup64F32(&vals, blk + c * 32);
            const word: u32 = @as(u32, sb.s) | (@as(u32, sb.b) << 16);
            std.mem.writeInt(u32, blk[qk_codes_per_block + c * 4 ..][0..4], word, .little);
        }
    }
}

pub fn packQ8ToQk4Into(buf: Buffer, off: *usize, lm: Q8Matrix) QkMatrix {
    const n: usize = lm.n;
    const k: usize = lm.k;
    const start = align64(off.*);
    const size = QkMatrix.byteSize(n, k);
    const tiles = n / qk_nt;
    const groups = k / qk_gs;
    const dst = buf.ptr + start;
    var job = Q8ToQk4PackJob{
        .codes = @ptrCast(lm.codes.ptr),
        .scales = @ptrCast(lm.scales.ptr),
        .dst = dst,
        .groups = groups,
        .k = k,
    };
    dispatch_apply_f(tiles, dispatch_get_global_queue(0, 0), &job, q8ToQk4PackWorker);
    @memset(dst[tiles * groups * qk_block_bytes ..][0..qk_block_bytes], 0);
    off.* = start + align64(size);
    return .{ .ref = buf.view(start), .n = lm.n, .k = lm.k };
}

const FitqPlain8ToQk4PackJob = struct {
    weights: [*]const u8,
    scales: [*]align(1) const f16,
    sign_in: ?[*]const u8,
    dst: [*]u8,
    groups: usize,
    k: usize,
    rot_in: usize,
};

fn fwhtInplaceF32(seg: []f32) void {
    const n = seg.len;
    if (n <= 1) return;
    var h: usize = 1;
    while (h < n) : (h <<= 1) {
        var i: usize = 0;
        while (i < n) : (i += h * 2) {
            for (0..h) |j| {
                const a = seg[i + j];
                const b = seg[i + j + h];
                seg[i + j] = a + b;
                seg[i + j + h] = a - b;
            }
        }
    }
    const inv_s: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
    for (seg) |*v| v.* *= inv_s;
}

fn fitqPlain8ToQk4PackWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const j: *const FitqPlain8ToQk4PackJob = @ptrCast(@alignCast(raw_ctx.?));
    const tile_dst = j.dst + tile_idx * j.groups * qk_block_bytes;
    const base_row = tile_idx * qk_nt;
    const rblk: usize = if (j.rot_in > 1) j.rot_in else qk_gs;
    std.debug.assert(rblk <= 1024 and (rblk % qk_gs) == 0);
    const groups_per_blk = rblk / qk_gs;
    var blk_buf: [1024]f32 = undefined;

    for (0..qk_nt) |c| {
        const r = base_row + c;
        const sr: f32 = @floatCast(j.scales[r]);
        const w_row = j.weights + r * j.k;
        var b0: usize = 0;
        var g_base: usize = 0;
        while (b0 < j.k) : ({
            b0 += rblk;
            g_base += groups_per_blk;
        }) {
            const seg = blk_buf[0..rblk];
            for (0..rblk) |i| {
                seg[i] = @as(f32, @floatFromInt(@as(i32, w_row[b0 + i]) - 128)) * sr;
            }
            if (j.rot_in > 1) {
                fwhtInplaceF32(seg);
                if (j.sign_in) |si| {
                    for (0..rblk) |i| {
                        const col = b0 + i;
                        if (((si[col >> 3] >> @as(u3, @truncate(col & 7))) & 1) != 0) {
                            seg[i] = -seg[i];
                        }
                    }
                }
            }
            for (0..groups_per_blk) |dg| {
                const g = g_base + dg;
                var vals: [qk_gs]f32 = undefined;
                @memcpy(&vals, seg[dg * qk_gs ..][0..qk_gs]);
                const blk = tile_dst + g * qk_block_bytes;
                const sb = quantGroup64F32(&vals, blk + c * 32);
                const word: u32 = @as(u32, sb.s) | (@as(u32, sb.b) << 16);
                std.mem.writeInt(u32, blk[qk_codes_per_block + c * 4 ..][0..4], word, .little);
            }
        }
    }
}

pub fn packFitqPlain8ToQk4Into(buf: Buffer, off: *usize, lm: fitq_mod.FitqMatrix) QkMatrix {
    const n: usize = lm.n;
    const k: usize = lm.k;
    const start = align64(off.*);
    const size = QkMatrix.byteSize(n, k);
    const tiles = n / qk_nt;
    const groups = k / qk_gs;
    const dst = buf.ptr + start;
    var job = FitqPlain8ToQk4PackJob{
        .weights = lm.weights.ptr,
        .scales = @ptrCast(lm.s_row.ptr),
        .sign_in = if (lm.sign_in) |sr| sr.ptr else null,
        .dst = dst,
        .groups = groups,
        .k = k,
        .rot_in = lm.rot_in,
    };
    dispatch_apply_f(tiles, dispatch_get_global_queue(0, 0), &job, fitqPlain8ToQk4PackWorker);
    @memset(dst[tiles * groups * qk_block_bytes ..][0..qk_block_bytes], 0);
    off.* = start + align64(size);
    return .{ .ref = buf.view(start), .n = lm.n, .k = lm.k };
}
