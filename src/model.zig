//! Clean-room Qwen3.5 / Qwen3.8 Hybrid GDN + GQA Metal forward engine.
//!
//! Zero Apple MLX. Zero TensorFold code. Supports:
//!   - Fast chunked prefill (1..128 rows)
//!   - Dedicated coalesced 32-col 128-bit qmv_1 for single-token decode (M == 1)
//!   - M5 hardware tensor-unit qk_{16,32,48} for multi-row speculative chain & tree verification (M = 2..128)
//!   - Fast speculative state commit (commitKeep) for both GDN and KV cache
//!   - Optional 5-layer hidden tap capture for DFlash2 drafting
const std = @import("std");
const shaders = @import("shaders");
const mtl = @import("metal4.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
const samp_mod = @import("sampler.zig");
const tfq5_mod = @import("tfq5.zig");
const fitq_mod = @import("fitq.zig");
const FitqMatrix = fitq_mod.FitqMatrix;
const ergo_mod = @import("ergo.zig");

const ModelConfig = cfg_mod.ModelConfig;
const ModelWeights = w_mod.ModelWeights;
const QkMatrix = w_mod.QkMatrix;
const AffineMatrix = w_mod.AffineMatrix;
const Bf16Matrix = w_mod.Bf16Matrix;
const Q8Matrix = w_mod.Q8Matrix;
const Tfq3Matrix = w_mod.Tfq3Matrix;
const Tfq5Matrix = w_mod.Tfq5Matrix;
const SubLinear = w_mod.SubLinear;
const LinearWeight = w_mod.LinearWeight;
const Buffer = mtl.Buffer;
const BufferRef = mtl.BufferRef;
const Pipeline = mtl.Pipeline;
const Size = mtl.Size;

extern "c" fn clock_gettime_nsec_np(clock: c_int) u64;
pub fn nowMs() f64 {
    return @as(f64, @floatFromInt(clock_gettime_nsec_np(8))) / 1e6;
}

pub const tap_layers = [5]usize{ 5, 19, 33, 47, 61 };

const QkParams = extern struct {
    M: i32,
    K: i32,
    N: i32,
    G: i32,
    first_row: i32,
    sums_stride: i32,
    tile_first: u32,
};

const EmbedParams = extern struct {
    rows: u32,
    hidden: u32,
};

const NormParams = extern struct {
    rows: u32,
    hidden: u32,
    sums_stride: u32,
    eps: f32,
};

const ScaleParams = extern struct {
    count: u32,
    scale: f32,
};

const PostNormResParams = extern struct {
    rows: u32,
    hidden: u32,
    sums_stride: u32,
    has_scalar: u32,
    eps: f32,
};

const SoftcapParams = extern struct {
    count: u32,
    cap: f32,
};

const GdnNormParams = extern struct {
    rows: u32,
    nv: u32,
    dv: u32,
    in_proj_stride: u32,
    z_offset: u32,
    sums_stride: u32,
    eps: f32,
};

const GdnConvParams = extern struct {
    rows: u32,
    nk: u32,
    nv: u32,
    qkv_dim: u32,
    in_proj_stride: u32,
    b_offset: u32,
    a_offset: u32,
    commit_single: u32,
    save_qkv: u32,
};

const GdnFusedStepParams = extern struct {
    nk: u32,
    nv: u32,
    qkv_dim: u32,
    in_proj_stride: u32,
    z_offset: u32,
    b_offset: u32,
    a_offset: u32,
    sums_stride: u32,
    write_sums: u32,
    eps: f32,
};

const GdnHistCommitParams = extern struct {
    qkv_dim: u32,
    in_proj_stride: u32,
    src0: u32,
    src1: u32,
    src2: u32,
};

const GdnScanParams = extern struct {
    rows: u32,
    nk: u32,
    nv: u32,
    commit_state: u32,
};

const AttnPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    eps: f32,
};

const Std128PrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    has_bias: u32,
    use_rope: u32,
    has_qk_norm: u32 = 0,
    eps: f32 = 1e-6,
};

const Std128Decode1Params = extern struct {
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    has_bias: u32,
    use_rope: u32,
    pos: u32,
    scale: f32,
    has_qk_norm: u32 = 0,
    sliding_window: u32 = 0,
    eps: f32 = 1e-6,
};

const GenPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    qkv_stride: u32,
    has_bias: u32,
    has_qk_norm: u32,
    use_rope: u32,
    has_v_norm: u32,
    k_eq_v: u32,
    rope_interleaved: u32,
    eps: f32,
};

const GenFlashParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    sums_stride: u32,
    base_pos: u32,
    is_tree: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
};

const MlaNormParams = extern struct {
    rows: u32,
    dim: u32,
    sums_stride: u32,
    has_bias: u32,
    eps: f32,
};

const MlaQPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    qk_nope_dim: u32,
    qk_rope_dim: u32,
    rope_interleaved: u32,
    rope_mscale: f32,
};

const MlaKvAParams = extern struct {
    rows: u32,
    kv_lora_rank: u32,
    qk_rope_dim: u32,
    sums_stride: u32,
    has_bias: u32,
    rope_interleaved: u32,
    eps: f32,
    rope_mscale: f32,
};

const MlaScatterParams = extern struct {
    rows: u32,
    num_heads: u32,
    qk_nope_dim: u32,
    qk_rope_dim: u32,
    v_dim: u32,
    kv_row_stride: u32,
};

const MlaFlashParams = extern struct {
    rows: u32,
    num_heads: u32,
    qk_dim: u32,
    v_dim: u32,
    kv_row_stride: u32,
    sums_stride: u32,
    base_pos: u32,
    is_tree: u32,
    scale: f32,
};

const LfmConvParams = extern struct {
    rows: u32,
    hidden: u32,
    l_cache: u32,
    sums_stride: u32,
    has_in_bias: u32,
    has_conv_bias: u32,
    commit_hist: u32,
};

const AddBiasParams = extern struct {
    rows: u32,
    cols: u32,
};

const SpliceParams = extern struct {
    rows: u32,
    hidden: u32,
};

const Qwen35Decode1Params = extern struct {
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    pos: u32,
    eps: f32,
    scale: f32,
};

const MambaConvParams = extern struct {
    rows: u32,
    inter_dim: u32,
    conv_dim: u32,
    in_proj_stride: u32,
    commit_hist: u32,
};

const MambaSsmParams = extern struct {
    rows: u32,
    num_heads: u32,
    head_dim: u32,
    n_groups: u32,
    d_state: u32,
    conv_dim: u32,
    in_proj_stride: u32,
    dt_offset: u32,
    commit_state: u32,
    dt_min: f32,
    dt_max: f32,
};

const MambaNormParams = extern struct {
    rows: u32,
    inter_dim: u32,
    n_groups: u32,
    group_size: u32,
    in_proj_stride: u32,
    sums_stride: u32,
    eps: f32,
};

const GateParams = extern struct {
    rows: u32,
    hidden: u32,
    n_experts: u32,
};

const TopkParams = extern struct {
    rows: u32,
    n_experts: u32,
    top_k: u32,
    norm_topk_prob: u32,
    routed_scaling_factor: f32,
    use_softmax: u32 = 0,
    has_e_bias: u32 = 1,
    n_group: u32 = 0,
    topk_group: u32 = 0,
};

const MoeSwigluParams = extern struct {
    rows: u32,
    top_k: u32,
    K: u32,
    N: u32,
    bits: u32,
    gs: u32,
    sb_dtype: u32,
    x_per_expert: u32,
    code_stride: u64,
    sb_stride: u64,
};

const MoeSwigluCombineParams = extern struct {
    rows: u32,
    hidden: u32,
    top_k: u32,
    has_shared: u32,
    shared_gated: u32,
    add_res: u32,
};

const Relu2Params = extern struct {
    rows: u32,
    width: u32,
    sums_stride: u32,
};

const SharedRelu2Params = extern struct {
    K: u32,
    N: u32,
    G: u32,
};

const MoeExpertParams = extern struct {
    rows: u32,
    top_k: u32,
    K: u32,
    N: u32,
    G: u32,
    apply_relu2: u32,
    x_per_expert: u32,
    expert_stride: u64,
};

const MoeCombineParams = extern struct {
    rows: u32,
    hidden: u32,
    top_k: u32,
};

const MoeBucketParams = extern struct {
    rows: u32,
    top_k: u32,
    n_experts: u32,
};

const MoeBatchedParams = extern struct {
    top_k: u32,
    n_experts: u32,
    K: u32,
    N: u32,
    G: u32,
    apply_relu2: u32,
    x_per_expert: u32,
    expert_stride: u64,
};

const MoeGatherSumsParams = extern struct {
    total_slots: u32,
    top_k: u32,
    K: u32,
    sums_stride: u32,
    identity: u32,
};

const MoeQkParams = extern struct {
    total_slots: u32,
    n_experts: u32,
    K: i32,
    N: i32,
    G: i32,
    sums_stride: i32,
    apply_relu2: u32,
    scatter_out: u32,
    expert_stride: u64,
};

const AttnFlashParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    sums_stride: u32,
    scale: f32,
    splits: u32,
    base_pos: u32,
    is_tree: u32,
    sliding_window: u32 = 0,
    softcap: f32 = 0.0,
};

const KvCompactParams = extern struct {
    base_pos: u32,
    keep_len: u32,
    row_u4: u32,
};

const MlpActParams = extern struct {
    rows: u32,
    inter: u32,
    sums_stride: u32,
};

const ArgmaxParams = extern struct {
    vocab: u32,
    chunks: u32,
    rows: u32,
};

const CopyParams = extern struct {
    count: u32,
};

const AffineParams = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    ldx: u32,
    ldo: u32,
    bits: u32,
    gs: u32,
    sb_dtype: u32,
    add_res: u32,
};

const Tfq3Dims = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    ldx: u32,
    ldo: u32,
    sr_split: u32,
    ksplit: u32,
    add_res: u32,
};

const Tfq3Pipes = struct {
    lib: mtl.Library,
    fwht_x: Pipeline,
    fwht_y: Pipeline,
    dec_fused1: [3]Pipeline,
    dec_fused2: [3]Pipeline,
    dec_fused4: [3]Pipeline,
    dec_2dsk8_1: [3]Pipeline,
    dec_2dsk8_2: [3]Pipeline,
    dec_2dsk8_4: [3]Pipeline,
    prefill: [3]Pipeline,

    fn compile(ctx: *mtl.Context) !Tfq3Pipes {
        const lib = try ctx.compileSource(shaders.tfq3, .fast);
        return .{
            .lib = lib,
            .fwht_x = try ctx.makePipeline(lib, "tfq3_fwht_x"),
            .fwht_y = try ctx.makePipeline(lib, "tfq3_fwht_y"),
            .dec_fused1 = .{
                try ctx.makePipeline(lib, "tfq3_dec_fused1_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused1_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused1_5b"),
            },
            .dec_fused2 = .{
                try ctx.makePipeline(lib, "tfq3_dec_fused2_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused2_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused2_5b"),
            },
            .dec_fused4 = .{
                try ctx.makePipeline(lib, "tfq3_dec_fused4_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused4_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused4_5b"),
            },
            .dec_2dsk8_1 = .{
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_1_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_1_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_1_5b"),
            },
            .dec_2dsk8_2 = .{
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_2_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_2_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_2_5b"),
            },
            .dec_2dsk8_4 = .{
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_4_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_4_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_4_5b"),
            },
            .prefill = .{
                try ctx.makePipeline(lib, "tfq3_prefill_3b"),
                try ctx.makePipeline(lib, "tfq3_prefill_4b"),
                try ctx.makePipeline(lib, "tfq3_prefill_5b"),
            },
        };
    }

    fn deinit(self: *Tfq3Pipes) void {
        self.fwht_x.deinit();
        self.fwht_y.deinit();
        for (self.dec_fused1) |p| p.deinit();
        for (self.dec_fused2) |p| p.deinit();
        for (self.dec_fused4) |p| p.deinit();
        for (self.dec_2dsk8_1) |p| p.deinit();
        for (self.dec_2dsk8_2) |p| p.deinit();
        for (self.dec_2dsk8_4) |p| p.deinit();
        for (self.prefill) |p| p.deinit();
        self.lib.deinit();
    }
};

const Tfq5Params = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    ldx: u32,
    ldo: u32,
    rate_x2: u32,
    has_su: u32,
    has_sv: u32,
    is_mixed: u32,
    add_res: u32,
    ksplit: u32,
    row_off: u32,
    k_off: u32,
    pad0: u32 = 0,
};

const Tfq5BucketParams = extern struct {
    total_slots: u32,
    n_experts: u32,
    chunk_m: u32,
};

const Tfq5SplitKParams = extern struct {
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    split_k: u32,
};

const Tfq5SplitKSharedParams = extern struct {
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    split_k: u32,
    q8_n: u32,
    q8_k: u32,
    q_per_row: u32,
};

const Tfq5BatchedSplitKSharedParams = extern struct {
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    split_k: u32,
    rows: u32,
    q8_n: u32,
    q8_k: u32,
    q_per_row: u32,
    q_ystep: u32,
    q_total_tgs: u32,
    pad0: u32 = 0,
};

const Tfq5DownReduceNormParams = extern struct {
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    split_k: u32,
    eps: f32,
};

const Tfq5MoeParams = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    add_res: u32,
    eps: f32,
};

const Tfq5Pipes = struct {
    lib: mtl.Library,
    fwht_x_bf16: Pipeline,
    fwht_y_bf16: Pipeline,
    gemv_bf16: Pipeline,
    gemv_f16: Pipeline,
    gemm_bf16: Pipeline,
    moe_up_relu2_bf16: Pipeline,
    moe_down_f32: Pipeline,
    moe_down_rmsnorm_sum_bf16: Pipeline,
    moe_gate_up_silu_bf16: Pipeline,
    moe_down_sum_bf16: Pipeline,
    moe_pre_fwht_x_bf16: Pipeline,
    moe_pre_fwht_x_packed_bf16: Pipeline,
    moe_up_r6_fused_rot: Pipeline,
    moe_down_r6_rot_f32: Pipeline,
    moe_r6_splitk_dot: Pipeline,
    moe_up_r6_reduce_rot: Pipeline,
    moe_down_r6_reduce_f32: Pipeline,
    moe_bucket: Pipeline,
    moe_bucket_hybrid: Pipeline,
    moe_bucket_4tier: Pipeline,
    moe_up_r6_batched: Pipeline,
    moe_down_r6_batched: Pipeline,
    moe_r6_batched_splitk_dot: Pipeline,
    moe_r6_splitk_dot_shared_up: Pipeline,
    moe_r6_splitk_dot_shared_down: Pipeline,
    moe_r6_splitk_dot_shared_perrow_up: Pipeline,
    moe_r6_splitk_dot_shared_perrow_down: Pipeline,
    moe_down_r6_reduce_norm_bf16: Pipeline,

    fn compile(ctx: *mtl.Context) !Tfq5Pipes {
        const lib = try ctx.compileSource(shaders.tfq5, .fast);
        return .{
            .lib = lib,
            .fwht_x_bf16 = try ctx.makePipeline(lib, "tfq5_fwht_x_bf16"),
            .fwht_y_bf16 = try ctx.makePipeline(lib, "tfq5_fwht_y_bf16"),
            .gemv_bf16 = try ctx.makePipeline(lib, "tfq5_gemv_bf16"),
            .gemv_f16 = try ctx.makePipeline(lib, "tfq5_gemv_f16"),
            .gemm_bf16 = try ctx.makePipeline(lib, "tfq5_gemm_bf16"),
            .moe_up_relu2_bf16 = try ctx.makePipeline(lib, "tfq5_moe_up_relu2_bf16"),
            .moe_down_f32 = try ctx.makePipeline(lib, "tfq5_moe_down_f32"),
            .moe_down_rmsnorm_sum_bf16 = try ctx.makePipeline(lib, "tfq5_moe_down_rmsnorm_sum_bf16"),
            .moe_gate_up_silu_bf16 = try ctx.makePipeline(lib, "tfq5_moe_gate_up_silu_bf16"),
            .moe_down_sum_bf16 = try ctx.makePipeline(lib, "tfq5_moe_down_sum_bf16"),
            .moe_pre_fwht_x_bf16 = try ctx.makePipeline(lib, "tfq5_moe_pre_fwht_x_bf16"),
            .moe_pre_fwht_x_packed_bf16 = try ctx.makePipeline(lib, "tfq5_moe_pre_fwht_x_packed_bf16"),
            .moe_up_r6_fused_rot = try ctx.makePipeline(lib, "tfq5_moe_up_r6_fused_rot"),
            .moe_down_r6_rot_f32 = try ctx.makePipeline(lib, "tfq5_moe_down_r6_rot_f32"),
            .moe_r6_splitk_dot = try ctx.makePipeline(lib, "tfq5_moe_r6_splitk_dot"),
            .moe_up_r6_reduce_rot = try ctx.makePipeline(lib, "tfq5_moe_up_r6_reduce_rot"),
            .moe_down_r6_reduce_f32 = try ctx.makePipeline(lib, "tfq5_moe_down_r6_reduce_f32"),
            .moe_bucket = try ctx.makePipeline(lib, "tfq5_moe_bucket"),
            .moe_bucket_hybrid = try ctx.makePipeline(lib, "tfq5_moe_bucket_hybrid"),
            .moe_bucket_4tier = try ctx.makePipeline(lib, "tfq5_moe_bucket_4tier"),
            .moe_up_r6_batched = try ctx.makePipeline(lib, "tfq5_moe_up_r6_batched"),
            .moe_down_r6_batched = try ctx.makePipeline(lib, "tfq5_moe_down_r6_batched"),
            .moe_r6_batched_splitk_dot = try ctx.makePipeline(lib, "tfq5_moe_r6_batched_splitk_dot"),
            .moe_r6_splitk_dot_shared_up = try ctx.makePipeline(lib, "tfq5_moe_r6_splitk_dot_shared_up"),
            .moe_r6_splitk_dot_shared_down = try ctx.makePipeline(lib, "tfq5_moe_r6_splitk_dot_shared_down"),
            .moe_r6_splitk_dot_shared_perrow_up = try ctx.makePipeline(lib, "tfq5_moe_r6_splitk_dot_shared_perrow_up"),
            .moe_r6_splitk_dot_shared_perrow_down = try ctx.makePipeline(lib, "tfq5_moe_r6_splitk_dot_shared_perrow_down"),
            .moe_down_r6_reduce_norm_bf16 = try ctx.makePipeline(lib, "tfq5_moe_down_r6_reduce_norm_bf16"),
        };
    }

    fn deinit(self: *Tfq5Pipes) void {
        self.fwht_x_bf16.deinit();
        self.fwht_y_bf16.deinit();
        self.gemv_bf16.deinit();
        self.gemv_f16.deinit();
        self.gemm_bf16.deinit();
        self.moe_up_relu2_bf16.deinit();
        self.moe_down_f32.deinit();
        self.moe_down_rmsnorm_sum_bf16.deinit();
        self.moe_gate_up_silu_bf16.deinit();
        self.moe_down_sum_bf16.deinit();
        self.moe_pre_fwht_x_bf16.deinit();
        self.moe_pre_fwht_x_packed_bf16.deinit();
        self.moe_up_r6_fused_rot.deinit();
        self.moe_down_r6_rot_f32.deinit();
        self.moe_r6_splitk_dot.deinit();
        self.moe_up_r6_reduce_rot.deinit();
        self.moe_down_r6_reduce_f32.deinit();
        self.moe_bucket.deinit();
        self.moe_bucket_hybrid.deinit();
        self.moe_bucket_4tier.deinit();
        self.moe_up_r6_batched.deinit();
        self.moe_down_r6_batched.deinit();
        self.moe_r6_batched_splitk_dot.deinit();
        self.moe_r6_splitk_dot_shared_up.deinit();
        self.moe_r6_splitk_dot_shared_down.deinit();
        self.moe_r6_splitk_dot_shared_perrow_up.deinit();
        self.moe_r6_splitk_dot_shared_perrow_down.deinit();
        self.moe_down_r6_reduce_norm_bf16.deinit();
        self.lib.deinit();
    }
};

const ErgoEmbedParams = extern struct {
    rows: u32,
    hidden: u32,
    embed_dtype: u32,
    eps: f32,
};

const ErgoResidualNormParams = extern struct {
    rows: u32,
    hidden: u32,
    has_shared: u32,
    has_next_norm: u32,
    eps: f32,
    pad0: u32 = 0,
};

const ErgoQkRopeParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    use_rope: u32,
    ring_size: u32,
    eps: f32,
};

const ErgoAttnSplitParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ring_size: u32,
    sliding_window: u32,
    split_k: u32,
    scale: f32,
    tree_base_pos: u32 = 0xFFFFFFFF,
};

const ErgoAttnParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ring_size: u32,
    sliding_window: u32,
    scale: f32,
};

const ErgoGlobalQkParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    max_ctx: u32,
    h128_mode: u32,
    eps: f32,
};

const ErgoLocalCopyParams = extern struct {
    pos_start: u32,
    count: u32,
    src_ring: u32,
    dst_ring: u32,
    kv_width: u32,
};

const ErgoGlobalSplitParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    max_ctx: u32,
    split_k: u32,
    scale: f32,
    tree_base_pos: u32 = 0xFFFFFFFF,
    h128_v: u32 = 0,
};

const ErgoBatchedLocalAttnParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ring_size: u32,
    sliding_window: u32,
    split_k: u32,
    scale: f32,
    pad: u32 = 0,
};

const ErgoBatchedGlobalAttnParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    max_ctx: u32,
    prefix_len: u32,
    split_k: u32,
    scale: f32,
    pad: u32 = 0,
};

const ErgoGlobalPrefillParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    max_ctx: u32,
    scale: f32,
    h128_v: u32 = 0,
};

const ErgoRouterParams = extern struct {
    rows: u32,
    hidden: u32,
    n_experts: u32,
    top_k: u32,
    has_bias: u32,
    routed_scaling_factor: f32,
};

const ErgoSparseQ8Params = extern struct {
    n: u32,
    k: u32,
    split_k: u32,
    add_res: u32,
};

const ErgoQ8Params = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    add_res: u32,
};

const ErgoExpertCombineParams = extern struct {
    rows: u32,
    hidden: u32,
    top_k: u32,
    eps: f32,
};

const ErgoPipes = struct {
    lib: mtl.Library,
    embed_norm: Pipeline,
    residual_norm: Pipeline,
    qk_norm_rope: Pipeline,
    flash_attn: Pipeline,
    router: Pipeline,
    relu2: Pipeline,
    expert_combine_bf16: Pipeline,
    expert_combine_f32: Pipeline,
    f32_to_bf16: Pipeline,
    q8_mv1_bf16: Pipeline,
    q8_mv1_relu2: Pipeline,
    q8_mv1_perrow_bf16: Pipeline,
    q8_mv1_perrow_relu2: Pipeline,
    rht512_bf16: Pipeline,
    q8_mv_bf16: Pipeline,
    q8_mv_relu2: Pipeline,
    q8_mma_bf16: Pipeline,
    q8_mma_relu2: Pipeline,
    router_logits: Pipeline,
    router_logits_1: Pipeline,
    router_topk: Pipeline,
    router_topk_256: Pipeline,
    expert_inv_rms_f32: Pipeline,
    expert_wsum_f32: Pipeline,
    expert_wsum_bf16: Pipeline,
    residual_norm_fast: Pipeline,
    residual_norm_wsum_fast: Pipeline,
    residual_norm_wsum_f32_fast: Pipeline,
    residual_norm_fast_i8: Pipeline,
    flash_attn_gqa8_split: Pipeline,
    flash_attn_gqa8_split_r4: Pipeline,
    flash_attn_gqa8_split_r8: Pipeline,
    flash_attn_merge: Pipeline,
    compact_x_g32_r1: Pipeline,
    q8_sparse_tiled_u4_r1: Pipeline,
    q8_sparse_reduce_bf16: Pipeline,
    local_kv_copy: Pipeline,
    qk_norm_global_hm_bf16: Pipeline,
    qk_norm_global_hm_i8: Pipeline,
    flash_attn_gqa8_split_hm_bf16: Pipeline,
    flash_attn_gqa8_split_hm_bf16_r4: Pipeline,
    flash_attn_gqa8_split_hm_i8: Pipeline,
    flash_attn_gqa8_split_hm_i8_r4: Pipeline,
    flash_attn_merge_hm: Pipeline,
    flash_attn_hm_bf16: Pipeline,
    flash_attn_local_batched: Pipeline,
    flash_attn_global_hm_batched_bf16: Pipeline,
    flash_attn_global_hm_batched_i8: Pipeline,
    nax_lib: ?mtl.Library = null,
    nax_fast_lib: ?mtl.Library = null,
    flash_attn_gqa8_nax_split: ?Pipeline = null,
    flash_attn_dec1_bf16_hm_nax: ?Pipeline = null,
    flash_attn_dec1_i8_hm_nax: ?Pipeline = null,
    flash_attn_ver_bf16_hm_nax: ?Pipeline = null,
    flash_attn_ver_bf16_hm_nax_r10_dv: ?Pipeline = null,
    flash_attn_ver_bf16_hm_nax_r16_dv: ?Pipeline = null,
    flash_attn_ver_i8_hm_nax_r8: ?Pipeline = null,
    flash_attn_ver_i8_hm_nax_r16: ?Pipeline = null,
    flash_attn_pp_bf16_hm_nax: ?Pipeline = null,
    flash_attn_pp_bf16_hm_nax_i8: ?Pipeline = null,
    flash_attn_pp_i8_hm_nax_8h: ?Pipeline = null,
    flash_attn_pp_i8_hm_nax_8h_i8: ?Pipeline = null,
    flash_attn_pp_i8_hm_nax_8h_dv32: ?Pipeline = null,
    q8_nax_16_bf16: ?Pipeline = null,
    q8_nax_16_relu2: ?Pipeline = null,
    q8_nax_32_bf16: ?Pipeline = null,
    q8_nax_32_relu2: ?Pipeline = null,
    q8_nax_64_bf16: ?Pipeline = null,
    q8_nax_64_relu2: ?Pipeline = null,
    q8_nax_deq64_bf16: ?Pipeline = null,
    q8_nax_deq64_relu2: ?Pipeline = null,
    q8_nax_128_bf16: ?Pipeline = null,
    q8_nax_128_relu2: ?Pipeline = null,
    q8_nax_256_bf16: ?Pipeline = null,
    q8_nax_256_relu2: ?Pipeline = null,
    flash_attn_prefill_nax: ?Pipeline = null,
    flash_attn_prefill_nax_i8: ?Pipeline = null,
    router_logits_nax: ?Pipeline = null,
    tfq5_up_nax: ?Pipeline = null,
    tfq5_down_nax: ?Pipeline = null,
    tfq5_up_nax128: ?Pipeline = null,
    tfq5_down_nax128: ?Pipeline = null,
    tfq5_up_post_fwht: ?Pipeline = null,
    tfq5_down_post_fwht_inv_rms: ?Pipeline = null,
    tfq5_down_post_fwht_norm_bf16: ?Pipeline = null,
    tfq5_down_post_fwht_norm_bf16_bucketed: ?Pipeline = null,
    tfq5_bsk_shared_up: ?Pipeline = null,
    tfq5_bsk_shared_down: ?Pipeline = null,
    tfq5_bsk_shared_perrow_up: ?Pipeline = null,
    tfq5_bsk_shared_perrow_down: ?Pipeline = null,
    q8_quantize_x_g128: ?Pipeline = null,
    q8_nax_i8_128_bf16: ?Pipeline = null,
    q8_nax_i8_128_relu2: ?Pipeline = null,
    q8_nax_i8_256_bf16: ?Pipeline = null,
    q8_nax_i8_256_relu2: ?Pipeline = null,
    q8_quantize_x_row: ?Pipeline = null,
    q8_quantize_x_row_rht512: ?Pipeline = null,
    q8_nax_i8_perrow_128x128_bf16: ?Pipeline = null,
    q8_nax_i8_perrow_128x128_relu2: ?Pipeline = null,
    q8_nax_i8_perrow_64x64_bf16: ?Pipeline = null,
    q8_nax_i8_perrow_64x64_relu2: ?Pipeline = null,
    q8_nax_16_perrow_bf16: ?Pipeline = null,
    q8_nax_16_perrow_relu2: ?Pipeline = null,
    tfq5_pre_fwht_x_packed_i8: ?Pipeline = null,
    tfq5_up_nax128_i8: ?Pipeline = null,
    tfq5_up_post_fwht_i8: ?Pipeline = null,
    tfq5_down_nax128_i8: ?Pipeline = null,
    tfq5_up_nax256_i8: ?Pipeline = null,
    tfq5_down_nax256_i8: ?Pipeline = null,
    tfq5_up_nax32_i8: ?Pipeline = null,
    tfq5_down_nax32_i8: ?Pipeline = null,
    tfq5_up_nax16_i8: ?Pipeline = null,
    tfq5_down_nax16_i8: ?Pipeline = null,

    fn compile(ctx: *mtl.Context) !ErgoPipes {
        const lib = try ctx.compileSource(shaders.ergo, .precise);
        var ep = ErgoPipes{
            .lib = lib,
            .embed_norm = try ctx.makePipeline(lib, "ergo_embed_norm_f32_bf16"),
            .residual_norm = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16"),
            .qk_norm_rope = try ctx.makePipeline(lib, "ergo_qk_norm_interleaved_rope"),
            .flash_attn = try ctx.makePipeline(lib, "ergo_flash_attn"),
            .router = try ctx.makePipeline(lib, "ergo_sigmoid_topk_router"),
            .relu2 = try ctx.makePipeline(lib, "ergo_relu2_bf16"),
            .expert_combine_bf16 = try ctx.makePipeline(lib, "ergo_expert_rmsnorm_weighted_sum"),
            .expert_combine_f32 = try ctx.makePipeline(lib, "ergo_expert_rmsnorm_weighted_sum_f32"),
            .f32_to_bf16 = try ctx.makePipeline(lib, "ergo_f32_to_bf16"),
            .q8_mv1_bf16 = try ctx.makePipeline(lib, "ergo_q8_mv1_bf16"),
            .q8_mv1_relu2 = try ctx.makePipeline(lib, "ergo_q8_mv1_relu2"),
            .q8_mv1_perrow_bf16 = try ctx.makePipeline(lib, "ergo_q8_mv1_perrow_bf16"),
            .q8_mv1_perrow_relu2 = try ctx.makePipeline(lib, "ergo_q8_mv1_perrow_relu2"),
            .rht512_bf16 = try ctx.makePipeline(lib, "ergo_rht512_bf16"),
            .q8_mv_bf16 = try ctx.makePipeline(lib, "ergo_q8_mv_bf16"),
            .q8_mv_relu2 = try ctx.makePipeline(lib, "ergo_q8_mv_relu2"),
            .q8_mma_bf16 = try ctx.makePipeline(lib, "ergo_q8_mma_bf16"),
            .q8_mma_relu2 = try ctx.makePipeline(lib, "ergo_q8_mma_relu2"),
            .router_logits = try ctx.makePipeline(lib, "ergo_router_logits"),
            .router_logits_1 = try ctx.makePipeline(lib, "ergo_router_logits_1"),
            .router_topk = try ctx.makePipeline(lib, "ergo_router_topk"),
            .router_topk_256 = try ctx.makePipeline(lib, "ergo_router_topk_256"),
            .expert_inv_rms_f32 = try ctx.makePipeline(lib, "ergo_expert_inv_rms_f32"),
            .expert_wsum_f32 = try ctx.makePipeline(lib, "ergo_expert_wsum_f32"),
            .expert_wsum_bf16 = try ctx.makePipeline(lib, "ergo_expert_wsum_bf16"),
            .residual_norm_fast = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16_fast"),
            .residual_norm_wsum_fast = try ctx.makePipeline(lib, "ergo_residual_norm_wsum_bf16_fast"),
            .residual_norm_wsum_f32_fast = try ctx.makePipeline(lib, "ergo_residual_norm_wsum_f32_fast"),
            .residual_norm_fast_i8 = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16_i8_fast"),
            .flash_attn_gqa8_split = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split"),
            .flash_attn_gqa8_split_r4 = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_r4"),
            .flash_attn_gqa8_split_r8 = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_r8"),
            .flash_attn_merge = try ctx.makePipeline(lib, "ergo_flash_attn_merge"),
            .compact_x_g32_r1 = try ctx.makePipeline(lib, "ergo_compact_x_g32_r1"),
            .q8_sparse_tiled_u4_r1 = try ctx.makePipeline(lib, "ergo_q8_sparse_tiled_u4_r1"),
            .q8_sparse_reduce_bf16 = try ctx.makePipeline(lib, "ergo_q8_sparse_reduce_bf16"),
            .local_kv_copy = try ctx.makePipeline(lib, "ergo_local_kv_copy"),
            .qk_norm_global_hm_bf16 = try ctx.makePipeline(lib, "ergo_qk_norm_global_hm_bf16"),
            .qk_norm_global_hm_i8 = try ctx.makePipeline(lib, "ergo_qk_norm_global_hm_i8"),
            .flash_attn_gqa8_split_hm_bf16 = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_hm_bf16"),
            .flash_attn_gqa8_split_hm_bf16_r4 = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_hm_bf16_r4"),
            .flash_attn_gqa8_split_hm_i8 = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_hm_i8"),
            .flash_attn_gqa8_split_hm_i8_r4 = try ctx.makePipeline(lib, "ergo_flash_attn_gqa8_split_hm_i8_r4"),
            .flash_attn_merge_hm = try ctx.makePipeline(lib, "ergo_flash_attn_merge_hm"),
            .flash_attn_hm_bf16 = try ctx.makePipeline(lib, "ergo_flash_attn_hm_bf16"),
            .flash_attn_local_batched = try ctx.makePipeline(lib, "ergo_flash_attn_local_batched"),
            .flash_attn_global_hm_batched_bf16 = try ctx.makePipeline(lib, "ergo_flash_attn_global_hm_batched_bf16"),
            .flash_attn_global_hm_batched_i8 = try ctx.makePipeline(lib, "ergo_flash_attn_global_hm_batched_i8"),
        };
        if (ctx.has_metal4) {
            if (ctx.compileSourceM4(shaders.ergo_nax, .precise)) |plib| {
                ep.nax_lib = plib;
                ep.flash_attn_prefill_nax = ctx.makePipeline(plib, "ergo_flash_attn_prefill_nax") catch null;
                ep.flash_attn_prefill_nax_i8 = ctx.makePipeline(plib, "ergo_flash_attn_prefill_nax_i8") catch null;
                ep.flash_attn_gqa8_nax_split = ctx.makePipeline(plib, "ergo_flash_attn_gqa8_nax_split") catch null;
                ep.flash_attn_dec1_bf16_hm_nax = ctx.makePipeline(plib, "ergo_flash_attn_dec1_bf16_hm_nax") catch null;
                ep.flash_attn_dec1_i8_hm_nax = ctx.makePipeline(plib, "ergo_flash_attn_dec1_i8_hm_nax") catch null;
                ep.flash_attn_ver_bf16_hm_nax = ctx.makePipeline(plib, "ergo_flash_attn_ver_bf16_hm_nax") catch null;
                ep.flash_attn_ver_bf16_hm_nax_r10_dv = ctx.makePipeline(plib, "ergo_flash_attn_ver_bf16_hm_nax_r10_dv") catch null;
                ep.flash_attn_ver_bf16_hm_nax_r16_dv = ctx.makePipeline(plib, "ergo_flash_attn_ver_bf16_hm_nax_r16_dv") catch null;
                ep.flash_attn_ver_i8_hm_nax_r8 = ctx.makePipeline(plib, "ergo_flash_attn_ver_i8_hm_nax_r8") catch null;
                ep.flash_attn_ver_i8_hm_nax_r16 = ctx.makePipeline(plib, "ergo_flash_attn_ver_i8_hm_nax_r16") catch null;
                ep.flash_attn_pp_bf16_hm_nax = ctx.makePipeline(plib, "ergo_flash_attn_pp_bf16_hm_nax") catch null;
                ep.flash_attn_pp_bf16_hm_nax_i8 = ctx.makePipeline(plib, "ergo_flash_attn_pp_bf16_hm_nax_i8") catch null;
                ep.flash_attn_pp_i8_hm_nax_8h = ctx.makePipeline(plib, "ergo_flash_attn_pp_i8_hm_nax_8h") catch null;
                ep.flash_attn_pp_i8_hm_nax_8h_i8 = ctx.makePipeline(plib, "ergo_flash_attn_pp_i8_hm_nax_8h_i8") catch null;
                ep.flash_attn_pp_i8_hm_nax_8h_dv32 = ctx.makePipeline(plib, "ergo_flash_attn_pp_i8_hm_nax_8h_dv32") catch null;
                const use_precise_all = (std.c.getenv("ERGO_NAX_PRECISE") != null);
                const flib_opt: ?mtl.Library = if (use_precise_all) null else (ctx.compileSourceM4(shaders.ergo_nax, .fast) catch null);
                if (flib_opt) |fl| ep.nax_fast_lib = fl;
                const nlib = flib_opt orelse plib;
                ep.q8_nax_16_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_16_bf16") catch null;
                ep.q8_nax_16_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_16_relu2") catch null;
                ep.q8_nax_32_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_32_bf16") catch null;
                ep.q8_nax_32_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_32_relu2") catch null;
                ep.q8_nax_64_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_64_bf16") catch null;
                ep.q8_nax_64_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_64_relu2") catch null;
                ep.q8_nax_deq64_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_deq64_bf16") catch null;
                ep.q8_nax_deq64_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_deq64_relu2") catch null;
                ep.q8_nax_128_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_128_bf16") catch null;
                ep.q8_nax_128_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_128_relu2") catch null;
                ep.q8_nax_256_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_256_bf16") catch null;
                ep.q8_nax_256_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_256_relu2") catch null;
                ep.router_logits_nax = ctx.makePipeline(nlib, "ergo_router_logits_nax") catch null;
                ep.tfq5_up_nax = ctx.makePipeline(nlib, "tfq5_moe_up_r6_nax") catch null;
                ep.tfq5_down_nax = ctx.makePipeline(nlib, "tfq5_moe_down_r6_nax") catch null;
                ep.tfq5_up_nax128 = ctx.makePipeline(nlib, "tfq5_moe_up_r6_nax128") catch null;
                ep.tfq5_down_nax128 = ctx.makePipeline(nlib, "tfq5_moe_down_r6_nax128") catch null;
                ep.tfq5_up_post_fwht = ctx.makePipeline(nlib, "tfq5_moe_up_post_fwht") catch null;
                ep.tfq5_down_post_fwht_inv_rms = ctx.makePipeline(nlib, "tfq5_moe_down_post_fwht_inv_rms") catch null;
                ep.tfq5_down_post_fwht_norm_bf16 = ctx.makePipeline(nlib, "tfq5_moe_down_post_fwht_norm_bf16") catch null;
                ep.tfq5_down_post_fwht_norm_bf16_bucketed = ctx.makePipeline(nlib, "tfq5_moe_down_post_fwht_norm_bf16_bucketed") catch null;
                ep.tfq5_bsk_shared_up = ctx.makePipeline(nlib, "tfq5_moe_r6_batched_splitk_dot_shared_up") catch null;
                ep.tfq5_bsk_shared_down = ctx.makePipeline(nlib, "tfq5_moe_r6_batched_splitk_dot_shared_down") catch null;
                ep.tfq5_bsk_shared_perrow_up = ctx.makePipeline(nlib, "tfq5_moe_r6_batched_splitk_dot_shared_perrow_up") catch null;
                ep.tfq5_bsk_shared_perrow_down = ctx.makePipeline(nlib, "tfq5_moe_r6_batched_splitk_dot_shared_perrow_down") catch null;
                ep.q8_quantize_x_g128 = ctx.makePipeline(nlib, "ergo_q8_quantize_x_g128") catch null;
                ep.q8_nax_i8_128_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_i8_128_bf16") catch null;
                ep.q8_nax_i8_128_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_i8_128_relu2") catch null;
                ep.q8_nax_i8_256_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_i8_256_bf16") catch null;
                ep.q8_nax_i8_256_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_i8_256_relu2") catch null;
                ep.q8_quantize_x_row = ctx.makePipeline(nlib, "ergo_q8_quantize_x_row") catch null;
                ep.q8_quantize_x_row_rht512 = ctx.makePipeline(nlib, "ergo_q8_quantize_x_row_rht512") catch null;
                ep.q8_nax_i8_perrow_128x128_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_i8_perrow_128x128_bf16") catch null;
                ep.q8_nax_i8_perrow_128x128_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_i8_perrow_128x128_relu2") catch null;
                ep.q8_nax_i8_perrow_64x64_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_i8_perrow_64x64_bf16") catch null;
                ep.q8_nax_i8_perrow_64x64_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_i8_perrow_64x64_relu2") catch null;
                ep.q8_nax_16_perrow_bf16 = ctx.makePipeline(nlib, "ergo_q8_nax_16_perrow_bf16") catch null;
                ep.q8_nax_16_perrow_relu2 = ctx.makePipeline(nlib, "ergo_q8_nax_16_perrow_relu2") catch null;
                ep.tfq5_pre_fwht_x_packed_i8 = ctx.makePipeline(nlib, "tfq5_moe_pre_fwht_x_packed_i8") catch null;
                ep.tfq5_up_nax128_i8 = ctx.makePipeline(nlib, "tfq5_moe_up_r6_nax128_i8") catch null;
                ep.tfq5_up_post_fwht_i8 = ctx.makePipeline(nlib, "tfq5_moe_up_post_fwht_i8") catch null;
                ep.tfq5_down_nax128_i8 = ctx.makePipeline(nlib, "tfq5_moe_down_r6_nax128_i8") catch null;
                ep.tfq5_up_nax256_i8 = ctx.makePipeline(nlib, "tfq5_moe_up_r6_nax256_i8") catch null;
                ep.tfq5_down_nax256_i8 = ctx.makePipeline(nlib, "tfq5_moe_down_r6_nax256_i8") catch null;
                ep.tfq5_up_nax32_i8 = ctx.makePipeline(nlib, "tfq5_moe_up_r6_nax32_i8") catch null;
                ep.tfq5_down_nax32_i8 = ctx.makePipeline(nlib, "tfq5_moe_down_r6_nax32_i8") catch null;
                ep.tfq5_up_nax16_i8 = ctx.makePipeline(nlib, "tfq5_moe_up_r6_nax16_i8") catch null;
                ep.tfq5_down_nax16_i8 = ctx.makePipeline(nlib, "tfq5_moe_down_r6_nax16_i8") catch null;
            } else |_| {}
        }
        return ep;
    }

    fn deinit(self: *ErgoPipes) void {
        self.embed_norm.deinit();
        self.residual_norm.deinit();
        self.qk_norm_rope.deinit();
        self.flash_attn.deinit();
        self.router.deinit();
        self.relu2.deinit();
        self.expert_combine_bf16.deinit();
        self.expert_combine_f32.deinit();
        self.f32_to_bf16.deinit();
        self.q8_mv1_bf16.deinit();
        self.q8_mv1_relu2.deinit();
        self.q8_mv1_perrow_bf16.deinit();
        self.q8_mv1_perrow_relu2.deinit();
        self.rht512_bf16.deinit();
        self.q8_mv_bf16.deinit();
        self.q8_mv_relu2.deinit();
        self.q8_mma_bf16.deinit();
        self.q8_mma_relu2.deinit();
        self.router_logits.deinit();
        self.router_logits_1.deinit();
        self.router_topk.deinit();
        self.router_topk_256.deinit();
        self.expert_inv_rms_f32.deinit();
        self.expert_wsum_f32.deinit();
        self.expert_wsum_bf16.deinit();
        self.residual_norm_fast.deinit();
        self.residual_norm_wsum_fast.deinit();
        self.residual_norm_wsum_f32_fast.deinit();
        self.residual_norm_fast_i8.deinit();
        self.flash_attn_gqa8_split.deinit();
        self.flash_attn_gqa8_split_r4.deinit();
        self.flash_attn_gqa8_split_r8.deinit();
        self.flash_attn_merge.deinit();
        self.compact_x_g32_r1.deinit();
        self.q8_sparse_tiled_u4_r1.deinit();
        self.q8_sparse_reduce_bf16.deinit();
        self.local_kv_copy.deinit();
        self.qk_norm_global_hm_bf16.deinit();
        self.qk_norm_global_hm_i8.deinit();
        self.flash_attn_gqa8_split_hm_bf16.deinit();
        self.flash_attn_gqa8_split_hm_bf16_r4.deinit();
        self.flash_attn_gqa8_split_hm_i8.deinit();
        self.flash_attn_gqa8_split_hm_i8_r4.deinit();
        self.flash_attn_merge_hm.deinit();
        self.flash_attn_hm_bf16.deinit();
        self.flash_attn_local_batched.deinit();
        self.flash_attn_global_hm_batched_bf16.deinit();
        self.flash_attn_global_hm_batched_i8.deinit();
        if (self.q8_nax_16_bf16) |p| p.deinit();
        if (self.q8_nax_16_relu2) |p| p.deinit();
        if (self.q8_nax_32_bf16) |p| p.deinit();
        if (self.q8_nax_32_relu2) |p| p.deinit();
        if (self.q8_nax_64_bf16) |p| p.deinit();
        if (self.q8_nax_64_relu2) |p| p.deinit();
        if (self.q8_nax_deq64_bf16) |p| p.deinit();
        if (self.q8_nax_deq64_relu2) |p| p.deinit();
        if (self.q8_nax_128_bf16) |p| p.deinit();
        if (self.q8_nax_128_relu2) |p| p.deinit();
        if (self.q8_nax_256_bf16) |p| p.deinit();
        if (self.q8_nax_256_relu2) |p| p.deinit();
        if (self.flash_attn_prefill_nax) |p| p.deinit();
        if (self.flash_attn_prefill_nax_i8) |p| p.deinit();
        if (self.router_logits_nax) |p| p.deinit();
        if (self.tfq5_up_nax) |p| p.deinit();
        if (self.tfq5_down_nax) |p| p.deinit();
        if (self.tfq5_up_nax128) |p| p.deinit();
        if (self.tfq5_down_nax128) |p| p.deinit();
        if (self.tfq5_up_post_fwht) |p| p.deinit();
        if (self.tfq5_down_post_fwht_inv_rms) |p| p.deinit();
        if (self.tfq5_down_post_fwht_norm_bf16) |p| p.deinit();
        if (self.tfq5_down_post_fwht_norm_bf16_bucketed) |p| p.deinit();
        if (self.tfq5_bsk_shared_up) |p| p.deinit();
        if (self.tfq5_bsk_shared_down) |p| p.deinit();
        if (self.tfq5_bsk_shared_perrow_up) |p| p.deinit();
        if (self.tfq5_bsk_shared_perrow_down) |p| p.deinit();
        if (self.q8_quantize_x_g128) |p| p.deinit();
        if (self.q8_nax_i8_128_bf16) |p| p.deinit();
        if (self.q8_nax_i8_128_relu2) |p| p.deinit();
        if (self.q8_nax_i8_256_bf16) |p| p.deinit();
        if (self.q8_nax_i8_256_relu2) |p| p.deinit();
        if (self.q8_quantize_x_row) |p| p.deinit();
        if (self.q8_quantize_x_row_rht512) |p| p.deinit();
        if (self.q8_nax_i8_perrow_128x128_bf16) |p| p.deinit();
        if (self.q8_nax_i8_perrow_128x128_relu2) |p| p.deinit();
        if (self.q8_nax_i8_perrow_64x64_bf16) |p| p.deinit();
        if (self.q8_nax_i8_perrow_64x64_relu2) |p| p.deinit();
        if (self.q8_nax_16_perrow_bf16) |p| p.deinit();
        if (self.q8_nax_16_perrow_relu2) |p| p.deinit();
        if (self.tfq5_pre_fwht_x_packed_i8) |p| p.deinit();
        if (self.tfq5_up_nax128_i8) |p| p.deinit();
        if (self.tfq5_up_post_fwht_i8) |p| p.deinit();
        if (self.tfq5_down_nax128_i8) |p| p.deinit();
        if (self.tfq5_up_nax256_i8) |p| p.deinit();
        if (self.tfq5_down_nax256_i8) |p| p.deinit();
        if (self.tfq5_up_nax32_i8) |p| p.deinit();
        if (self.tfq5_down_nax32_i8) |p| p.deinit();
        if (self.tfq5_up_nax16_i8) |p| p.deinit();
        if (self.tfq5_down_nax16_i8) |p| p.deinit();
        if (self.flash_attn_gqa8_nax_split) |p| p.deinit();
        if (self.flash_attn_dec1_bf16_hm_nax) |p| p.deinit();
        if (self.flash_attn_dec1_i8_hm_nax) |p| p.deinit();
        if (self.flash_attn_ver_bf16_hm_nax) |p| p.deinit();
        if (self.flash_attn_ver_bf16_hm_nax_r10_dv) |p| p.deinit();
        if (self.flash_attn_ver_bf16_hm_nax_r16_dv) |p| p.deinit();
        if (self.flash_attn_ver_i8_hm_nax_r8) |p| p.deinit();
        if (self.flash_attn_ver_i8_hm_nax_r16) |p| p.deinit();
        if (self.flash_attn_pp_bf16_hm_nax) |p| p.deinit();
        if (self.flash_attn_pp_bf16_hm_nax_i8) |p| p.deinit();
        if (self.flash_attn_pp_i8_hm_nax_8h) |p| p.deinit();
        if (self.flash_attn_pp_i8_hm_nax_8h_i8) |p| p.deinit();
        if (self.flash_attn_pp_i8_hm_nax_8h_dv32) |p| p.deinit();
        if (self.nax_fast_lib) |nl| nl.deinit();
        if (self.nax_lib) |nl| nl.deinit();
        self.lib.deinit();
    }
};


const FitqEmbedParams = extern struct {
    rows: u32,
    hidden: u32,
    eps: f32,
    pad: u32 = 0,
};

const FitqRhtParams = extern struct {
    rows: u32,
    dim: u32,
    block: u32,
    has_sign: u32,
    apply_relu2: u32,
    add_res: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const FitqMatmulParams = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    w: u32,
    code_id: u32,
    unit: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const FitqMoeParams = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    shared_x: u32,
    apply_relu2: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const FitqFastRhtParams = extern struct {
    rows: u32,
    dim: u32,
    has_sign: u32,
    apply_relu2: u32,
    add_res: u32,
    split_k: u32,
    code_id: u32,
    unit: f32,
};

const FitqDenseParams = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    w: u32,
    code_id: u32,
    split_k: u32,
    unit: f32,
    rot_out: u32,
};

const FitqFastMoeParams = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    split_k: u32,
    shared_x: u32,
    eps: f32,
    task_stride: u32,
};

const FitqBucketParams = extern struct {
    total_slots: u32,
    n_experts: u32,
    chunk_m: u32,
    task_stride: u32,
};

const FitqDenseRhtParams = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    has_out_sign: u32,
    apply_relu2: u32,
    add_res: u32,
    unit: f32,
    pad0: u32 = 0,
};

const FitqBucket5Params = extern struct {
    total_slots: u32,
    n_experts: u32,
    heavy_min: u32,
    task_stride: u32,
    up_nx: u32,
    dn_nx: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const FitqFaMergeRhtParams = extern struct {
    rows: u32,
    num_heads: u32,
    split_k: u32,
    h128_v: u32,
    has_sign: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

const FitqWqkvPostParams = extern struct {
    rows: u32,
    n_kblks: u32,
    dim: u32,
    split_k: u32,
    code_id: u32,
    unit: f32,
    has_sign: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ring_size: u32,
    max_ctx: u32,
    is_local: u32,
    eps: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

const FitqResNormRhtParams = extern struct {
    rows: u32,
    hidden: u32,
    has_shared: u32,
    has_next_norm: u32,
    eps: f32,
    out_mode: u32,
    has_sign: u32,
    pad: u32 = 0,
};

const FitqSharedUpPostParams = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    split_k: u32,
    code_id: u32,
    unit: f32,
    has_out_sign: u32,
    has_dn_sign: u32,
};

const FitqRouterBucketParams = extern struct {
    rows: u32,
    top_k: u32,
    n_experts: u32,
    chunk_m: u32,
    task_stride: u32,
    routed_scaling_factor: f32,
    up_x_grid: u32,
    up_z_grid: u32,
    dn_x_grid: u32,
    dn_z_grid: u32,
    ctg_mode: u32 = 0,
    pad0: u32 = 0,
};

const FitqRouterInvRParams = extern struct {
    rows: u32,
    hidden: u32,
    n_experts: u32,
    top_k: u32,
    has_bias: u32,
    routed_scaling_factor: f32,
    eps: f32,
    pad: u32 = 0,
};

const FitqSharedUpPostV10Params = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    split_k: u32,
    code_id: u32,
    unit: f32,
    has_out_sign: u32,
    has_dn_sign: u32,
    use_inv_r: u32,
    eps: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const FitqFastPipes = struct {
    lib: mtl.Library,
    rht_in_f32: Pipeline,
    rht_in_bf16: Pipeline,
    plain8_r1_lmhead: Pipeline,
    plain8_r1_f32: Pipeline,
    plain8_nax16_sk: Pipeline,
    plain8_nax16_bf16: Pipeline,
    plain8_nax64_f32: Pipeline,
    plain8_nax64_bf16: Pipeline,
    plain8_nax128_f32: Pipeline,
    plain8_nax128_bf16: Pipeline,
    dense_reduce_rht: Pipeline,
    rht_out_128_bf16: Pipeline,
    rht_out_128_bf16_8sg: Pipeline,
    packed_r1_sk: [5]Pipeline,
    packed_nax16_sk: [5]Pipeline,
    packed_nax64: [5]Pipeline,
    packed_nax128: [5]Pipeline,
    moe_bucket_dual: Pipeline,
    moe_gather_x_bf16: Pipeline,
    moe_r1: [4]Pipeline,
    moe_bsk_up: [4]Pipeline,
    moe_bsk_down: [4]Pipeline,
    moe_up_nax32: [4]Pipeline,
    moe_down_nax32: [4]Pipeline,
    moe_up_nax64: [4]Pipeline,
    moe_down_nax64: [4]Pipeline,
    moe_up_post_f32: Pipeline,
    moe_up_post_nax_bf16: Pipeline,
    moe_down_reduce_rht_128: Pipeline,
    moe_down_nax_rht_inv_rms: Pipeline,
    // v4 INT8 x INT8 -> INT32 Apple M5 NAX Prefill Rocket Booster (133-148+ TOPS!)
    quant_f32_to_i8: Pipeline,
    plain8_i8_nax128: Pipeline,
    packed_i8_nax128: [5]Pipeline,
    moe_gather_x_i8: Pipeline,
    moe_up_post_nax_i8: Pipeline,
    moe_up_i8_nax32: [4]Pipeline,
    moe_down_i8_nax32: [4]Pipeline,
    moe_up_i8_nax64: [4]Pipeline,
    moe_down_i8_nax64: [4]Pipeline,
    moe_up_i8_nax128: [4]Pipeline,
    moe_down_i8_nax128: [4]Pipeline,
    // v5 Roofline Hill-Climb Kernels
    plain8_r1_2row_lmhead: Pipeline,
    plain8_r1_2row_f32: Pipeline,
    plain8_r1_4row_lmhead: Pipeline,
    plain8_r1_4row_f32: Pipeline,
    rht_in_both: Pipeline,
    fa_merge_rht_f32: Pipeline,
    fa_merge_rht_bf16: Pipeline,
    res_norm_rht: Pipeline,
    res_norm_wsum_f32_sq_rht: Pipeline,
    shared_up_post_rht_f32: Pipeline,
    shared_up_post_rht_bf16: Pipeline,
    router_topk_bucket_dual: Pipeline,
    moe_down_reduce_rht_128_sq: Pipeline,
    moe_r1_down_fused: [4]Pipeline,
    // v7 Roofline Contiguous Single-tr Multi-Tile + Zero-Barrier plain8 r=2..16 Kernels
    moe_up_post_bf16: Pipeline,
    packed_r1_ctg_f32: [5]Pipeline,
    packed_r1_ctg_bf16: [5]Pipeline,
    moe_r1_ctg_f32: [4]Pipeline,
    moe_r1_ctg_bf16: [4]Pipeline,
    moe_bsk_ctg_f32_up: [4]Pipeline,
    moe_bsk_ctg_f32_down: [4]Pipeline,
    moe_bsk_ctg_bf16_up: [4]Pipeline,
    moe_bsk_ctg_bf16_down: [4]Pipeline,
    plain8_r2_16_reg: Pipeline,
    plain8_r1_bf16x_f32: Pipeline,
    plain8_r1_bf16x_lmhead: Pipeline,
    // v8 Roofline Rocket Kernels
    moe_r1_ctg_any_f32: Pipeline,
    moe_r1_ctg_any_bf16: Pipeline,
    moe_r1_smem_t3_f32: Pipeline,
    moe_r1_smem_t3_bf16: Pipeline,
    packed_r1_ctg64_f32_t4: Pipeline,
    packed_r1_ctg64_bf16_t4: Pipeline,
    packed_r1_ctg64_f32_t6: Pipeline,
    packed_r1_ctg64_bf16_t6: Pipeline,
    plain8_r1_v8_f32x_f32: Pipeline,
    plain8_r1_v8_f32x_lmhead: Pipeline,
    plain8_r1_v8_bf16x_f32: Pipeline,
    plain8_r1_v8_bf16x_lmhead: Pipeline,
    plain8_r1_v8_sk_f32x: Pipeline,
    plain8_r1_v8_sk_bf16x: Pipeline,
    packed_r2_16_ctg_t4: Pipeline,
    packed_r2_16_ctg_t5: Pipeline,
    packed_r2_16_ctg_t6: Pipeline,
    // v9 FP16-X Rocket + Fused wqkv->QK-Norm-RoPE Kernels
    rht_in_f16: Pipeline,
    fa_merge_rht_f16: Pipeline,
    shared_up_post_rht_f16: Pipeline,
    moe_up_post_f16: Pipeline,
    plain8_r1_v9_f16_f32: Pipeline,
    plain8_r1_v9_f16_lmhead: Pipeline,
    packed_r1_ctg64_f16_t4: Pipeline,
    packed_r1_ctg64_f16_t6: Pipeline,
    packed_r1_ctg_f16: [5]Pipeline,
    moe_r1_ctg_any_f16: Pipeline,
    moe_bsk_ctg_f16_up: [4]Pipeline,
    moe_bsk_ctg_f16_down: [4]Pipeline,
    moe_bsk_ctg_f16_cm16_up: [4]Pipeline,
    moe_bsk_ctg_f16_cm16_down: [4]Pipeline,
    plain8_r2_16_reg_f16: Pipeline,
    packed_r2_16_ctg_f16_t4: Pipeline,
    packed_r2_16_ctg_f16_t5: Pipeline,
    packed_r2_16_ctg_f16_t6: Pipeline,
    packed_nax16_sk_f16_t4: Pipeline,
    packed_nax16_sk_f16_t5: Pipeline,
    packed_nax16_sk_f16_t6: Pipeline,
    plain8_nax16_bf16_f16: Pipeline,
    wqkv_reduce_rht_qk_norm: Pipeline,
    // v10 Parallel Boundary 1 & 2 + 256-thr Coalesced RHT + plain8 NAX16 FP16-X
    dense_reduce_rht_sq: Pipeline,
    rht_out_128_bf16_sq: Pipeline,
    b2_combine_sq: Pipeline,
    res_norm_rht_8tg_f16: Pipeline,
    res_update_8tg: Pipeline,
    norm_rht_8tg_f16: Pipeline,
    wqkv_reduce_rht_qk_norm_invr: Pipeline,
    router_logits_1_invr: Pipeline,
    router_logits_invr: Pipeline,
    shared_up_post_rht_f16_v10: Pipeline,
    moe_up_post_f16_v10: Pipeline,
    fa_merge_rht_f16_v10: Pipeline,
    plain8_nax16_sk_f16: Pipeline,
    // v11 Coalesced 128-Byte Unit-Stride t3 + Software-Pipelined Hoisted Loads
    moe_r1_ctg_any_f16_v11: Pipeline,
    packed_r1_ctg64_f16_v11_t4: Pipeline,
    packed_r1_ctg64_f16_v11_t6: Pipeline,
    plain8_r1_v11_u4_f32: Pipeline,
    plain8_r1_v11_u4_lmhead: Pipeline,
    b2_combine_sq_u4: Pipeline,
    // v14 Prefill Roofline Hill-Climb Kernels (8-SG NAX256, 5-tier indirect MoE, 1-pass RHT+I8, 4KB up_post, 1-pass down_norm_bf16)
    rht_in_1024_i8: Pipeline,
    plain8_i8_nax256: Pipeline,
    packed_i8_nax256: [5]Pipeline,
    moe_bucket_5tier: Pipeline,
    moe_up_post_nax_i8_v14: Pipeline,
    moe_down_nax_rht_norm_bf16_bkt: Pipeline,
    moe_i8_nax256_f32: [4]Pipeline,
    moe_i8_nax128_4sg_f32: [4]Pipeline,
    moe_i8_nax64_4sg_f32: [4]Pipeline,
    moe_i8_nax32_4sg_f32: [4]Pipeline,
    moe_i8_nax16_4sg_f32: [4]Pipeline,
    plain8_i8_nax128x128_rht: Pipeline,
    packed_i8_nax128_rht_t4: Pipeline,
    packed_i8_nax128_rht_t5: Pipeline,

    fn compile(ctx: *mtl.Context) !FitqFastPipes {
        const lib = try ctx.compileSourceM4(shaders.fitq_fast, .precise);
        errdefer lib.deinit();
        const cnames = [_][]const u8{ "t3", "t3p5", "t4", "t5", "t6" };
        var bn: [64]u8 = undefined;
        var out: FitqFastPipes = .{
            .lib = lib,
            .rht_in_f32 = try ctx.makePipeline(lib, "fitq_fast_rht_in_1024_f32"),
            .rht_in_bf16 = try ctx.makePipeline(lib, "fitq_fast_rht_in_1024_bf16"),
            .plain8_r1_lmhead = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_lmhead"),
            .plain8_r1_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_f32"),
            .plain8_nax16_sk = try ctx.makePipeline(lib, "fitq_fast_plain8_nax16_sk"),
            .plain8_nax16_bf16 = try ctx.makePipeline(lib, "fitq_fast_plain8_nax16_bf16"),
            .plain8_nax64_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_nax64_f32"),
            .plain8_nax64_bf16 = try ctx.makePipeline(lib, "fitq_fast_plain8_nax64_bf16"),
            .plain8_nax128_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_nax128_f32"),
            .plain8_nax128_bf16 = try ctx.makePipeline(lib, "fitq_fast_plain8_nax128_bf16"),
            .dense_reduce_rht = try ctx.makePipeline(lib, "fitq_fast_dense_reduce_rht_out"),
            .rht_out_128_bf16 = try ctx.makePipeline(lib, "fitq_fast_rht_out_128_bf16"),
            .rht_out_128_bf16_8sg = try ctx.makePipeline(lib, "fitq_fast_rht_out_128_bf16_8sg"),
            .packed_r1_sk = undefined,
            .packed_nax16_sk = undefined,
            .packed_nax64 = undefined,
            .packed_nax128 = undefined,
            .moe_bucket_dual = try ctx.makePipeline(lib, "fitq_fast_moe_bucket_dual"),
            .moe_gather_x_bf16 = try ctx.makePipeline(lib, "fitq_fast_moe_gather_x_bf16"),
            .moe_r1 = undefined,
            .moe_bsk_up = undefined,
            .moe_bsk_down = undefined,
            .moe_up_nax32 = undefined,
            .moe_down_nax32 = undefined,
            .moe_up_nax64 = undefined,
            .moe_down_nax64 = undefined,
            .moe_up_post_f32 = try ctx.makePipeline(lib, "fitq_fast_moe_up_reduce_relu2_rht_f32"),
            .moe_up_post_nax_bf16 = try ctx.makePipeline(lib, "fitq_fast_moe_up_nax_post_relu2_rht_bf16"),
            .moe_down_reduce_rht_128 = try ctx.makePipeline(lib, "fitq_fast_moe_down_reduce_rht_128_f32"),
            .moe_down_nax_rht_inv_rms = try ctx.makePipeline(lib, "fitq_fast_moe_down_nax_rht_inv_rms"),
            .quant_f32_to_i8 = try ctx.makePipeline(lib, "fitq_fast_quant_f32_to_i8_row"),
            .plain8_i8_nax128 = try ctx.makePipeline(lib, "fitq_fast_plain8_i8_nax128_f32"),
            .packed_i8_nax128 = undefined,
            .moe_gather_x_i8 = try ctx.makePipeline(lib, "fitq_fast_moe_gather_x_i8"),
            .moe_up_post_nax_i8 = try ctx.makePipeline(lib, "fitq_fast_moe_up_post_nax_i8"),
            .moe_up_i8_nax32 = undefined,
            .moe_down_i8_nax32 = undefined,
            .moe_up_i8_nax64 = undefined,
            .moe_down_i8_nax64 = undefined,
            .moe_up_i8_nax128 = undefined,
            .moe_down_i8_nax128 = undefined,
            .plain8_r1_2row_lmhead = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_2row_lmhead"),
            .plain8_r1_2row_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_2row_f32"),
            .plain8_r1_4row_lmhead = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_4row_lmhead"),
            .plain8_r1_4row_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_4row_f32"),
            .rht_in_both = try ctx.makePipeline(lib, "fitq_fast_rht_in_1024_both"),
            .fa_merge_rht_f32 = try ctx.makePipeline(lib, "fitq_fast_fa_merge_rht_f32"),
            .fa_merge_rht_bf16 = try ctx.makePipeline(lib, "fitq_fast_fa_merge_rht_bf16"),
            .res_norm_rht = try ctx.makePipeline(lib, "fitq_fast_res_norm_rht"),
            .res_norm_wsum_f32_sq_rht = try ctx.makePipeline(lib, "fitq_fast_res_norm_wsum_f32_sq_rht"),
            .shared_up_post_rht_f32 = try ctx.makePipeline(lib, "fitq_fast_shared_up_post_rht_f32"),
            .shared_up_post_rht_bf16 = try ctx.makePipeline(lib, "fitq_fast_shared_up_post_rht_bf16"),
            .router_topk_bucket_dual = try ctx.makePipeline(lib, "fitq_fast_router_topk_bucket_dual"),
            .moe_down_reduce_rht_128_sq = try ctx.makePipeline(lib, "fitq_fast_moe_down_reduce_rht_128_sq"),
            .moe_r1_down_fused = undefined,
            .moe_up_post_bf16 = try ctx.makePipeline(lib, "fitq_fast_moe_up_reduce_relu2_rht_bf16"),
            .packed_r1_ctg_f32 = undefined,
            .packed_r1_ctg_bf16 = undefined,
            .moe_r1_ctg_f32 = undefined,
            .moe_r1_ctg_bf16 = undefined,
            .moe_bsk_ctg_f32_up = undefined,
            .moe_bsk_ctg_f32_down = undefined,
            .moe_bsk_ctg_bf16_up = undefined,
            .moe_bsk_ctg_bf16_down = undefined,
            .plain8_r2_16_reg = try ctx.makePipeline(lib, "fitq_fast_plain8_r2_16_reg"),
            .plain8_r1_bf16x_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_bf16x_f32"),
            .plain8_r1_bf16x_lmhead = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_bf16x_lmhead"),
            .moe_r1_ctg_any_f32 = try ctx.makePipeline(lib, "fitq_fast_moe_r1_ctg_any_f32"),
            .moe_r1_ctg_any_bf16 = try ctx.makePipeline(lib, "fitq_fast_moe_r1_ctg_any_bf16"),
            .moe_r1_smem_t3_f32 = try ctx.makePipeline(lib, "fitq_fast_moe_r1_smem_t3_f32"),
            .moe_r1_smem_t3_bf16 = try ctx.makePipeline(lib, "fitq_fast_moe_r1_smem_t3_bf16"),
            .packed_r1_ctg64_f32_t4 = try ctx.makePipeline(lib, "fitq_fast_packed_r1_ctg64_f32_t4"),
            .packed_r1_ctg64_bf16_t4 = try ctx.makePipeline(lib, "fitq_fast_packed_r1_ctg64_bf16_t4"),
            .packed_r1_ctg64_f32_t6 = try ctx.makePipeline(lib, "fitq_fast_packed_r1_ctg64_f32_t6"),
            .packed_r1_ctg64_bf16_t6 = try ctx.makePipeline(lib, "fitq_fast_packed_r1_ctg64_bf16_t6"),
            .plain8_r1_v8_f32x_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v8_f32x_f32"),
            .plain8_r1_v8_f32x_lmhead = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v8_f32x_lmhead"),
            .plain8_r1_v8_bf16x_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v8_bf16x_f32"),
            .plain8_r1_v8_bf16x_lmhead = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v8_bf16x_lmhead"),
            .plain8_r1_v8_sk_f32x = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v8_sk_f32x"),
            .plain8_r1_v8_sk_bf16x = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v8_sk_bf16x"),
            .packed_r2_16_ctg_t4 = try ctx.makePipeline(lib, "fitq_fast_packed_r2_16_ctg_t4"),
            .packed_r2_16_ctg_t5 = try ctx.makePipeline(lib, "fitq_fast_packed_r2_16_ctg_t5"),
            .packed_r2_16_ctg_t6 = try ctx.makePipeline(lib, "fitq_fast_packed_r2_16_ctg_t6"),
            .rht_in_f16 = try ctx.makePipeline(lib, "fitq_fast_rht_in_1024_f16"),
            .fa_merge_rht_f16 = try ctx.makePipeline(lib, "fitq_fast_fa_merge_rht_f16"),
            .shared_up_post_rht_f16 = try ctx.makePipeline(lib, "fitq_fast_shared_up_post_rht_f16"),
            .moe_up_post_f16 = try ctx.makePipeline(lib, "fitq_fast_moe_up_reduce_relu2_rht_f16"),
            .plain8_r1_v9_f16_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v9_f16_f32"),
            .plain8_r1_v9_f16_lmhead = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v9_f16_lmhead"),
            .packed_r1_ctg64_f16_t4 = try ctx.makePipeline(lib, "fitq_fast_packed_r1_ctg64_f16_t4"),
            .packed_r1_ctg64_f16_t6 = try ctx.makePipeline(lib, "fitq_fast_packed_r1_ctg64_f16_t6"),
            .packed_r1_ctg_f16 = undefined,
            .moe_r1_ctg_any_f16 = try ctx.makePipeline(lib, "fitq_fast_moe_r1_ctg_any_f16"),
            .moe_bsk_ctg_f16_up = undefined,
            .moe_bsk_ctg_f16_down = undefined,
            .moe_bsk_ctg_f16_cm16_up = undefined,
            .moe_bsk_ctg_f16_cm16_down = undefined,
            .plain8_r2_16_reg_f16 = try ctx.makePipeline(lib, "fitq_fast_plain8_r2_16_reg_f16"),
            .packed_r2_16_ctg_f16_t4 = try ctx.makePipeline(lib, "fitq_fast_packed_r2_16_ctg_f16_t4"),
            .packed_r2_16_ctg_f16_t5 = try ctx.makePipeline(lib, "fitq_fast_packed_r2_16_ctg_f16_t5"),
            .packed_r2_16_ctg_f16_t6 = try ctx.makePipeline(lib, "fitq_fast_packed_r2_16_ctg_f16_t6"),
            .packed_nax16_sk_f16_t4 = try ctx.makePipeline(lib, "fitq_fast_packed_nax16_sk_f16_t4"),
            .packed_nax16_sk_f16_t5 = try ctx.makePipeline(lib, "fitq_fast_packed_nax16_sk_f16_t5"),
            .packed_nax16_sk_f16_t6 = try ctx.makePipeline(lib, "fitq_fast_packed_nax16_sk_f16_t6"),
            .plain8_nax16_bf16_f16 = try ctx.makePipeline(lib, "fitq_fast_plain8_nax16_bf16_f16"),
            .wqkv_reduce_rht_qk_norm = try ctx.makePipeline(lib, "fitq_fast_wqkv_reduce_rht_qk_norm"),
            .dense_reduce_rht_sq = try ctx.makePipeline(lib, "fitq_fast_dense_reduce_rht_out_sq"),
            .rht_out_128_bf16_sq = try ctx.makePipeline(lib, "fitq_fast_rht_out_128_bf16_sq"),
            .b2_combine_sq = try ctx.makePipeline(lib, "fitq_fast_b2_combine_sq"),
            .res_norm_rht_8tg_f16 = try ctx.makePipeline(lib, "fitq_fast_res_norm_rht_8tg_f16"),
            .res_update_8tg = try ctx.makePipeline(lib, "fitq_fast_res_update_8tg"),
            .norm_rht_8tg_f16 = try ctx.makePipeline(lib, "fitq_fast_norm_rht_8tg_f16"),
            .wqkv_reduce_rht_qk_norm_invr = try ctx.makePipeline(lib, "fitq_fast_wqkv_reduce_rht_qk_norm_invr"),
            .router_logits_1_invr = try ctx.makePipeline(lib, "fitq_fast_router_logits_1_invr"),
            .router_logits_invr = try ctx.makePipeline(lib, "fitq_fast_router_logits_invr"),
            .shared_up_post_rht_f16_v10 = try ctx.makePipeline(lib, "fitq_fast_shared_up_post_rht_f16_v10"),
            .moe_up_post_f16_v10 = try ctx.makePipeline(lib, "fitq_fast_moe_up_post_f16_v10"),
            .fa_merge_rht_f16_v10 = try ctx.makePipeline(lib, "fitq_fast_fa_merge_rht_f16_v10"),
            .plain8_nax16_sk_f16 = try ctx.makePipeline(lib, "fitq_fast_plain8_nax16_sk_f16"),
            .moe_r1_ctg_any_f16_v11 = try ctx.makePipeline(lib, "fitq_fast_moe_r1_ctg_any_f16_v11"),
            .packed_r1_ctg64_f16_v11_t4 = try ctx.makePipeline(lib, "fitq_fast_packed_r1_ctg64_f16_v11_t4"),
            .packed_r1_ctg64_f16_v11_t6 = try ctx.makePipeline(lib, "fitq_fast_packed_r1_ctg64_f16_v11_t6"),
            .plain8_r1_v11_u4_f32 = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v11_u4_f32"),
            .plain8_r1_v11_u4_lmhead = try ctx.makePipeline(lib, "fitq_fast_plain8_r1_v11_u4_lmhead"),
            .b2_combine_sq_u4 = try ctx.makePipeline(lib, "fitq_fast_b2_combine_sq_u4"),
            .rht_in_1024_i8 = try ctx.makePipeline(lib, "fitq_fast_rht_in_1024_i8"),
            .plain8_i8_nax256 = try ctx.makePipeline(lib, "fitq_fast_plain8_i8_nax256_f32"),
            .packed_i8_nax256 = undefined,
            .moe_bucket_5tier = try ctx.makePipeline(lib, "fitq_fast_moe_bucket_5tier_indirect"),
            .moe_up_post_nax_i8_v14 = try ctx.makePipeline(lib, "fitq_fast_moe_up_post_nax_i8_v14"),
            .moe_down_nax_rht_norm_bf16_bkt = try ctx.makePipeline(lib, "fitq_fast_moe_down_nax_rht_norm_bf16_bkt"),
            .moe_i8_nax256_f32 = undefined,
            .moe_i8_nax128_4sg_f32 = undefined,
            .moe_i8_nax64_4sg_f32 = undefined,
            .moe_i8_nax32_4sg_f32 = undefined,
            .moe_i8_nax16_4sg_f32 = undefined,
            .plain8_i8_nax128x128_rht = try ctx.makePipeline(lib, "fitq_fast_plain8_i8_nax128x128_rht_bf16"),
            .packed_i8_nax128_rht_t4 = try ctx.makePipeline(lib, "fitq_fast_packed_i8_nax128_n64x2_rht_t4"),
            .packed_i8_nax128_rht_t5 = try ctx.makePipeline(lib, "fitq_fast_packed_i8_nax128x128_rht_t5"),
        };
        for (cnames, 0..) |cn, i| {
            out.packed_r1_sk[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_packed_r1_splitk_{s}", .{cn}) catch unreachable);
            out.packed_r1_ctg_f32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_packed_r1_ctg_f32_{s}", .{cn}) catch unreachable);
            out.packed_r1_ctg_bf16[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_packed_r1_ctg_bf16_{s}", .{cn}) catch unreachable);
            out.packed_r1_ctg_f16[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_packed_r1_ctg_f16_{s}", .{cn}) catch unreachable);
            out.packed_nax16_sk[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_packed_nax16_sk_{s}", .{cn}) catch unreachable);
            out.packed_nax64[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_packed_nax64_{s}", .{cn}) catch unreachable);
            out.packed_nax128[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_packed_nax128_{s}", .{cn}) catch unreachable);
            out.packed_i8_nax128[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_packed_i8_nax128_{s}", .{cn}) catch unreachable);
            out.packed_i8_nax256[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_packed_i8_nax256_{s}", .{cn}) catch unreachable);
        }
        for (0..4) |i| {
            const cn = cnames[i];
            out.moe_r1[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_r1_{s}", .{cn}) catch unreachable);
            out.moe_r1_ctg_f32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_r1_ctg_f32_{s}", .{cn}) catch unreachable);
            out.moe_r1_ctg_bf16[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_r1_ctg_bf16_{s}", .{cn}) catch unreachable);
            out.moe_bsk_up[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_up_{s}", .{cn}) catch unreachable);
            out.moe_bsk_down[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_down_{s}", .{cn}) catch unreachable);
            out.moe_bsk_ctg_f32_up[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_ctg_f32_up_{s}", .{cn}) catch unreachable);
            out.moe_bsk_ctg_f32_down[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_ctg_f32_down_{s}", .{cn}) catch unreachable);
            out.moe_bsk_ctg_bf16_up[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_ctg_bf16_up_{s}", .{cn}) catch unreachable);
            out.moe_bsk_ctg_bf16_down[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_ctg_bf16_down_{s}", .{cn}) catch unreachable);
            out.moe_bsk_ctg_f16_up[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_ctg_f16_up_{s}", .{cn}) catch unreachable);
            out.moe_bsk_ctg_f16_down[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_ctg_f16_down_{s}", .{cn}) catch unreachable);
            out.moe_bsk_ctg_f16_cm16_up[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_ctg_f16_cm16_up_{s}", .{cn}) catch unreachable);
            out.moe_bsk_ctg_f16_cm16_down[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_bsk_ctg_f16_cm16_down_{s}", .{cn}) catch unreachable);
            out.moe_up_nax32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_up_nax32_{s}", .{cn}) catch unreachable);
            out.moe_down_nax32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_down_nax32_{s}", .{cn}) catch unreachable);
            out.moe_up_nax64[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_up_nax64_{s}", .{cn}) catch unreachable);
            out.moe_down_nax64[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_down_nax64_{s}", .{cn}) catch unreachable);
            out.moe_up_i8_nax32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_up_i8_nax32_{s}", .{cn}) catch unreachable);
            out.moe_down_i8_nax32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_down_i8_nax32_{s}", .{cn}) catch unreachable);
            out.moe_up_i8_nax64[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_up_i8_nax32x2_{s}", .{cn}) catch unreachable);
            out.moe_down_i8_nax64[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_down_i8_nax32x2_{s}", .{cn}) catch unreachable);
            out.moe_up_i8_nax128[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_up_i8_nax64x2_{s}", .{cn}) catch unreachable);
            out.moe_down_i8_nax128[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_down_i8_nax64x2_{s}", .{cn}) catch unreachable);
            out.moe_r1_down_fused[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_r1_down_fused_{s}", .{cn}) catch unreachable);
            out.moe_i8_nax256_f32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_i8_nax256_f32_{s}", .{cn}) catch unreachable);
            out.moe_i8_nax128_4sg_f32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_i8_nax128_4sg_f32_{s}", .{cn}) catch unreachable);
            out.moe_i8_nax64_4sg_f32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_i8_nax64_4sg_f32_{s}", .{cn}) catch unreachable);
            out.moe_i8_nax32_4sg_f32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_i8_nax32_4sg_f32_{s}", .{cn}) catch unreachable);
            out.moe_i8_nax16_4sg_f32[i] = try ctx.makePipeline(lib, std.fmt.bufPrint(&bn, "fitq_fast_moe_i8_nax16_4sg_f32_{s}", .{cn}) catch unreachable);
        }
        return out;
    }

    fn deinit(self: *FitqFastPipes) void {
        self.rht_in_f32.deinit();
        self.rht_in_bf16.deinit();
        self.plain8_r1_lmhead.deinit();
        self.plain8_r1_f32.deinit();
        self.plain8_nax16_sk.deinit();
        self.plain8_nax16_bf16.deinit();
        self.plain8_nax64_f32.deinit();
        self.plain8_nax64_bf16.deinit();
        self.plain8_nax128_f32.deinit();
        self.plain8_nax128_bf16.deinit();
        self.dense_reduce_rht.deinit();
        self.rht_out_128_bf16.deinit();
        self.rht_out_128_bf16_8sg.deinit();
        for (0..5) |i| {
            self.packed_r1_sk[i].deinit();
            self.packed_nax16_sk[i].deinit();
            self.packed_nax64[i].deinit();
            self.packed_nax128[i].deinit();
        }
        self.moe_bucket_dual.deinit();
        self.moe_gather_x_bf16.deinit();
        for (0..4) |i| {
            self.moe_r1[i].deinit();
            self.moe_bsk_up[i].deinit();
            self.moe_bsk_down[i].deinit();
            self.moe_up_nax32[i].deinit();
            self.moe_down_nax32[i].deinit();
            self.moe_up_nax64[i].deinit();
            self.moe_down_nax64[i].deinit();
        }
        self.moe_up_post_f32.deinit();
        self.moe_up_post_nax_bf16.deinit();
        self.moe_down_reduce_rht_128.deinit();
        self.moe_down_nax_rht_inv_rms.deinit();
        self.quant_f32_to_i8.deinit();
        self.plain8_i8_nax128.deinit();
        for (0..5) |i| self.packed_i8_nax128[i].deinit();
        self.moe_gather_x_i8.deinit();
        self.moe_up_post_nax_i8.deinit();
        for (0..4) |i| {
            self.moe_up_i8_nax32[i].deinit();
            self.moe_down_i8_nax32[i].deinit();
            self.moe_up_i8_nax64[i].deinit();
            self.moe_down_i8_nax64[i].deinit();
            self.moe_up_i8_nax128[i].deinit();
            self.moe_down_i8_nax128[i].deinit();
            self.moe_r1_down_fused[i].deinit();
        }
        self.plain8_r1_2row_lmhead.deinit();
        self.plain8_r1_2row_f32.deinit();
        self.plain8_r1_4row_lmhead.deinit();
        self.plain8_r1_4row_f32.deinit();
        self.rht_in_both.deinit();
        self.moe_up_post_bf16.deinit();
        for (0..5) |i| {
            self.packed_r1_ctg_f32[i].deinit();
            self.packed_r1_ctg_bf16[i].deinit();
        }
        for (0..4) |i| {
            self.moe_r1_ctg_f32[i].deinit();
            self.moe_r1_ctg_bf16[i].deinit();
            self.moe_bsk_ctg_f32_up[i].deinit();
            self.moe_bsk_ctg_f32_down[i].deinit();
            self.moe_bsk_ctg_bf16_up[i].deinit();
            self.moe_bsk_ctg_bf16_down[i].deinit();
        }
        self.plain8_r2_16_reg.deinit();
        self.plain8_r1_bf16x_f32.deinit();
        self.plain8_r1_bf16x_lmhead.deinit();
        self.moe_r1_ctg_any_f32.deinit();
        self.moe_r1_ctg_any_bf16.deinit();
        self.moe_r1_smem_t3_f32.deinit();
        self.moe_r1_smem_t3_bf16.deinit();
        self.packed_r1_ctg64_f32_t4.deinit();
        self.packed_r1_ctg64_bf16_t4.deinit();
        self.packed_r1_ctg64_f32_t6.deinit();
        self.packed_r1_ctg64_bf16_t6.deinit();
        self.plain8_r1_v8_f32x_f32.deinit();
        self.plain8_r1_v8_f32x_lmhead.deinit();
        self.plain8_r1_v8_bf16x_f32.deinit();
        self.plain8_r1_v8_bf16x_lmhead.deinit();
        self.plain8_r1_v8_sk_f32x.deinit();
        self.plain8_r1_v8_sk_bf16x.deinit();
        self.packed_r2_16_ctg_t4.deinit();
        self.packed_r2_16_ctg_t5.deinit();
        self.packed_r2_16_ctg_t6.deinit();
        self.rht_in_f16.deinit();
        self.fa_merge_rht_f16.deinit();
        self.shared_up_post_rht_f16.deinit();
        self.moe_up_post_f16.deinit();
        self.plain8_r1_v9_f16_f32.deinit();
        self.plain8_r1_v9_f16_lmhead.deinit();
        self.packed_r1_ctg64_f16_t4.deinit();
        self.packed_r1_ctg64_f16_t6.deinit();
        for (0..5) |i| self.packed_r1_ctg_f16[i].deinit();
        self.moe_r1_ctg_any_f16.deinit();
        for (0..4) |i| {
            self.moe_bsk_ctg_f16_up[i].deinit();
            self.moe_bsk_ctg_f16_down[i].deinit();
        }
        self.plain8_r2_16_reg_f16.deinit();
        self.packed_r2_16_ctg_f16_t4.deinit();
        self.packed_r2_16_ctg_f16_t5.deinit();
        self.packed_r2_16_ctg_f16_t6.deinit();
        self.packed_nax16_sk_f16_t4.deinit();
        self.packed_nax16_sk_f16_t5.deinit();
        self.packed_nax16_sk_f16_t6.deinit();
        self.plain8_nax16_bf16_f16.deinit();
        self.wqkv_reduce_rht_qk_norm.deinit();
        self.dense_reduce_rht_sq.deinit();
        self.rht_out_128_bf16_sq.deinit();
        self.b2_combine_sq.deinit();
        self.res_norm_rht_8tg_f16.deinit();
        self.res_update_8tg.deinit();
        self.norm_rht_8tg_f16.deinit();
        self.wqkv_reduce_rht_qk_norm_invr.deinit();
        self.router_logits_1_invr.deinit();
        self.router_logits_invr.deinit();
        self.shared_up_post_rht_f16_v10.deinit();
        self.moe_up_post_f16_v10.deinit();
        self.fa_merge_rht_f16_v10.deinit();
        self.plain8_nax16_sk_f16.deinit();
        self.moe_r1_ctg_any_f16_v11.deinit();
        self.packed_r1_ctg64_f16_v11_t4.deinit();
        self.packed_r1_ctg64_f16_v11_t6.deinit();
        self.plain8_r1_v11_u4_f32.deinit();
        self.plain8_r1_v11_u4_lmhead.deinit();
        self.b2_combine_sq_u4.deinit();
        self.rht_in_1024_i8.deinit();
        self.plain8_i8_nax256.deinit();
        for (0..5) |i| self.packed_i8_nax256[i].deinit();
        self.moe_bucket_5tier.deinit();
        self.moe_up_post_nax_i8_v14.deinit();
        self.moe_down_nax_rht_norm_bf16_bkt.deinit();
        for (0..4) |i| {
            self.moe_i8_nax256_f32[i].deinit();
            self.moe_i8_nax128_4sg_f32[i].deinit();
            self.moe_i8_nax64_4sg_f32[i].deinit();
            self.moe_i8_nax32_4sg_f32[i].deinit();
            self.moe_i8_nax16_4sg_f32[i].deinit();
        }
        self.plain8_i8_nax128x128_rht.deinit();
        self.packed_i8_nax128_rht_t4.deinit();
        self.packed_i8_nax128_rht_t5.deinit();
        self.fa_merge_rht_f32.deinit();
        self.fa_merge_rht_bf16.deinit();
        self.res_norm_rht.deinit();
        self.res_norm_wsum_f32_sq_rht.deinit();
        self.shared_up_post_rht_f32.deinit();
        self.shared_up_post_rht_bf16.deinit();
        self.router_topk_bucket_dual.deinit();
        self.moe_down_reduce_rht_128_sq.deinit();
        self.lib.deinit();
    }
};

const FitqPipes = struct {
    lib: mtl.Library,
    embed_norm_int8: Pipeline,
    rht_in_bf16: Pipeline,
    rht_out_bf16: Pipeline,
    matmul_packed: Pipeline,
    matmul_plain8: Pipeline,
    moe_rht_in: Pipeline,
    moe_matmul_packed: Pipeline,
    moe_rht_out: Pipeline,
    fast: ?FitqFastPipes = null,

    fn compile(ctx: *mtl.Context) !FitqPipes {
        const lib = ctx.compileSourceM4(shaders.fitq, .precise) catch try ctx.compileSource(shaders.fitq, .precise);
        errdefer lib.deinit();
        const fast_opt: ?FitqFastPipes = if (ctx.has_metal4 and std.c.getenv("ERGO_NO_FAST_FITQ") == null)
            (FitqFastPipes.compile(ctx) catch |err| blk_ff: {
                std.debug.print("WARNING: FitqFastPipes.compile failed: {s} — falling back to slow scalar FITQ!\n", .{@errorName(err)});
                break :blk_ff null;
            })
        else
            null;
        return .{
            .lib = lib,
            .embed_norm_int8 = try ctx.makePipeline(lib, "fitq_embed_norm_int8_f32_bf16"),
            .rht_in_bf16 = try ctx.makePipeline(lib, "fitq_rht_in_bf16_to_f32"),
            .rht_out_bf16 = try ctx.makePipeline(lib, "fitq_rht_out_f32_to_bf16"),
            .matmul_packed = try ctx.makePipeline(lib, "fitq_matmul_packed_f32"),
            .matmul_plain8 = try ctx.makePipeline(lib, "fitq_matmul_plain8_f32"),
            .moe_rht_in = try ctx.makePipeline(lib, "fitq_moe_rht_in_f32"),
            .moe_matmul_packed = try ctx.makePipeline(lib, "fitq_moe_matmul_packed_f32"),
            .moe_rht_out = try ctx.makePipeline(lib, "fitq_moe_rht_out_f32"),
            .fast = fast_opt,
        };
    }

    fn deinit(self: *FitqPipes) void {
        if (self.fast) |*fp| fp.deinit();
        self.embed_norm_int8.deinit();
        self.rht_in_bf16.deinit();
        self.rht_out_bf16.deinit();
        self.matmul_packed.deinit();
        self.matmul_plain8.deinit();
        self.moe_rht_in.deinit();
        self.moe_matmul_packed.deinit();
        self.moe_rht_out.deinit();
        self.lib.deinit();
    }
};

pub const Pipelines = struct {
    libs: [6]mtl.Library, // qk_universal, norm_ops, attention, mlp_ops, sample, affine_any
    gdn_lib: ?mtl.Library = null,
    mamba_lib: ?mtl.Library = null,
    moe_lib: ?mtl.Library = null,
    qk_m5_lib: ?mtl.Library = null,
    tfq3: ?Tfq3Pipes = null,
    tfq5: ?Tfq5Pipes = null,
    fitq: ?FitqPipes = null,
    ergo: ?ErgoPipes = null,
    has_tensor_ops: bool = false,
    qk_16: ?Pipeline = null,
    qk_32: ?Pipeline = null,
    qk_48: ?Pipeline = null,
    qk_64: ?Pipeline = null,
    moe_expert_qk16_batched: ?Pipeline = null,
    qmm_simd_8: Pipeline,
    qmm_simd_16: Pipeline,
    qmv_1: Pipeline,
    qmv_1_8col: Pipeline,
    qmv_1_sk2: Pipeline,
    qmv_1_narrow: Pipeline,
    qmv_1_silu_mul: Pipeline,
    qmv_1_silu_mul_sk4: Pipeline,
    qmv_1_argmax: Pipeline,
    qmv_affine_any: Pipeline,
    qmm_affine_any: Pipeline,
    bf16_linear_mv1: Pipeline,
    bf16_linear_mm: Pipeline,
    embed_lookup_any: Pipeline,
    embed_lookup: Pipeline,
    rms_norm_sums: Pipeline,
    add_rms_norm_sums: Pipeline,
    rms_norm_1_sg: Pipeline,
    rms_norm_1_wide: Pipeline,
    scale_bf16: Pipeline,
    norm_res_norm_sums: Pipeline,
    lfm2_short_conv_sums: Pipeline,
    add_bias_bf16: Pipeline,
    splice_vision_embs: Pipeline,
    gdn_norm_gate_sums: Pipeline,
    gdn_conv: ?Pipeline = null,
    gdn_commit_history: ?Pipeline = null,
    gdn_scan_1: ?Pipeline = null,
    gdn_scan_2: ?Pipeline = null,
    gdn_scan_4: ?Pipeline = null,
    gdn_scan_8: ?Pipeline = null,
    gdn_conv_batched: ?Pipeline = null,
    gdn_scan_batched: ?Pipeline = null,
    gdn_fused_step_1: ?Pipeline = null,
    gdn_conv_scan_split_1: ?Pipeline = null,
    gdn_scan_record_corr: ?Pipeline = null,
    gdn_rewind_dual: ?Pipeline = null,
    attn_qk_rope_store: Pipeline,
    attn_qk_rope_store_forked: Pipeline,
    attn_flash_fused: Pipeline,
    attn_flash_forked: Pipeline,
    attn_flash_split: Pipeline,
    attn_merge_gate_sums: Pipeline,
    attn_std128_rope_store: Pipeline,
    attn_std128_flash: Pipeline,
    attn_std128_decode_1: Pipeline,
    attn_qwen35_decode_1: Pipeline,
    attn_std128_prefill: Pipeline,
    attn_gen_rope_store: Pipeline,
    attn_gen_flash: Pipeline,
    mla_rms_norm_sums: Pipeline,
    mla_q_rope: Pipeline,
    mla_kv_a_norm_rope: Pipeline,
    mla_kv_b_scatter: Pipeline,
    mla_flash_attn: Pipeline,
    kv_compact_gather: Pipeline,
    kv_compact_scatter: Pipeline,
    gu_activate_sums: Pipeline,
    geglu_activate_sums: Pipeline,
    logit_softcap: Pipeline,
    argmax_stage1: Pipeline,
    argmax_stage2: Pipeline,
    copy_u4: Pipeline,
    // Nemotron-H Mamba-2 + Sparse MoE + General SwiGLU MoE kernels (compiled on demand)
    mamba2_conv_silu: ?Pipeline = null,
    mamba2_ssm_scan: ?Pipeline = null,
    mamba2_norm_gate_sums: ?Pipeline = null,
    moe_gate_logits: ?Pipeline = null,
    moe_topk_select: ?Pipeline = null,
    relu2_sums: ?Pipeline = null,
    qmv_1_relu2: ?Pipeline = null,
    moe_expert_qmv: ?Pipeline = null,
    moe_combine_shared: ?Pipeline = null,
    moe_bucket_tokens: ?Pipeline = null,
    moe_expert_qmm_batched: ?Pipeline = null,
    moe_gather_x_sums: ?Pipeline = null,
    moe_swiglu_gu_qk4: ?Pipeline = null,
    moe_swiglu_gu_affine: ?Pipeline = null,
    moe_swiglu_dn_affine: ?Pipeline = null,
    moe_swiglu_gu_bf16: ?Pipeline = null,
    moe_swiglu_dn_bf16: ?Pipeline = null,
    moe_shared_gate_scalar: ?Pipeline = null,
    moe_combine_swiglu: ?Pipeline = null,

    pub fn compile(ctx: *mtl.Context, arch: cfg_mod.Arch, has_tfq3: bool, has_tfq5: bool, has_fitq: bool, has_swiglu_moe: bool) !Pipelines {
        const l_qku = try ctx.compileSource(shaders.qk_universal, .fast);
        const l_norm = try ctx.compileSource(shaders.norm_ops, .fast);
        const l_attn = try ctx.compileSource(shaders.attention, .fast);
        const l_mlp = try ctx.compileSource(shaders.mlp_ops, .fast);
        const l_sample = try ctx.compileSource(shaders.sample, .fast);
        const l_aff = try ctx.compileSource(shaders.affine_any, .fast);

        var qk_m5_lib: ?mtl.Library = null;
        var qk_16: ?Pipeline = null;
        var qk_32: ?Pipeline = null;
        var qk_48: ?Pipeline = null;
        var qk_64: ?Pipeline = null;
        var moe_qk16: ?Pipeline = null;
        var has_tensor_ops = false;

        if (!ctx.force_simd) {
            if (ctx.compileSourceM4(shaders.qk, .fast)) |l_qk| {
                const p16 = ctx.makePipeline(l_qk, "qk_16") catch null;
                const p32 = if (p16 != null) ctx.makePipeline(l_qk, "qk_32") catch null else null;
                const p48 = if (p32 != null) ctx.makePipeline(l_qk, "qk_48") catch null else null;
                const p64 = if (p48 != null) ctx.makePipeline(l_qk, "qk_64") catch null else null;
                if (p16 != null and p32 != null and p48 != null and p64 != null) {
                    qk_m5_lib = l_qk;
                    qk_16 = p16;
                    qk_32 = p32;
                    qk_48 = p48;
                    qk_64 = p64;
                    if (arch == .nemotron_h) {
                        moe_qk16 = ctx.makePipeline(l_qk, "moe_expert_qk16_batched") catch null;
                    }
                    has_tensor_ops = true;
                } else {
                    if (p64) |p| p.deinit();
                    if (p48) |p| p.deinit();
                    if (p32) |p| p.deinit();
                    if (p16) |p| p.deinit();
                    l_qk.deinit();
                }
            } else |_| {}
        }
        ctx.has_tensor_ops = has_tensor_ops;

        var p = Pipelines{
            .libs = .{ l_qku, l_norm, l_attn, l_mlp, l_sample, l_aff },
            .qk_m5_lib = qk_m5_lib,
            .has_tensor_ops = has_tensor_ops,
            .qk_16 = qk_16,
            .qk_32 = qk_32,
            .qk_48 = qk_48,
            .qk_64 = qk_64,
            .moe_expert_qk16_batched = moe_qk16,
            .qmm_simd_8 = try ctx.makePipeline(l_qku, "qmm_simd_8"),
            .qmm_simd_16 = try ctx.makePipeline(l_qku, "qmm_simd_16"),
            .qmv_1 = try ctx.makePipeline(l_qku, "qmv_1"),
            .qmv_1_8col = try ctx.makePipeline(l_qku, "qmv_1_8col"),
            .qmv_1_sk2 = try ctx.makePipeline(l_qku, "qmv_1_sk2"),
            .qmv_1_narrow = try ctx.makePipeline(l_qku, "qmv_1_narrow"),
            .qmv_1_silu_mul = try ctx.makePipeline(l_qku, "qmv_1_silu_mul"),
            .qmv_1_silu_mul_sk4 = try ctx.makePipeline(l_qku, "qmv_1_silu_mul_sk4"),
            .qmv_1_argmax = try ctx.makePipeline(l_qku, "qmv_1_argmax"),
            .qmv_affine_any = try ctx.makePipeline(l_aff, "qmv_affine_any"),
            .qmm_affine_any = try ctx.makePipeline(l_aff, "qmm_affine_any"),
            .bf16_linear_mv1 = try ctx.makePipeline(l_aff, "bf16_linear_mv1"),
            .bf16_linear_mm = try ctx.makePipeline(l_aff, "bf16_linear_mm"),
            .embed_lookup_any = try ctx.makePipeline(l_aff, "embed_lookup_any"),
            .embed_lookup = try ctx.makePipeline(l_norm, "embed_lookup"),
            .rms_norm_sums = try ctx.makePipeline(l_norm, "rms_norm_sums"),
            .add_rms_norm_sums = try ctx.makePipeline(l_norm, "add_rms_norm_sums"),
            .rms_norm_1_sg = try ctx.makePipeline(l_norm, "rms_norm_1_sg"),
            .rms_norm_1_wide = try ctx.makePipeline(l_norm, "rms_norm_1_wide"),
            .scale_bf16 = try ctx.makePipeline(l_norm, "scale_bf16"),
            .norm_res_norm_sums = try ctx.makePipeline(l_norm, "norm_res_norm_sums"),
            .lfm2_short_conv_sums = try ctx.makePipeline(l_norm, "lfm2_short_conv_sums"),
            .add_bias_bf16 = try ctx.makePipeline(l_norm, "add_bias_bf16"),
            .splice_vision_embs = try ctx.makePipeline(l_norm, "splice_vision_embs"),
            .gdn_norm_gate_sums = try ctx.makePipeline(l_norm, "gdn_norm_gate_sums"),
            .attn_qk_rope_store = try ctx.makePipeline(l_attn, "attn_qk_rope_store"),
            .attn_qk_rope_store_forked = try ctx.makePipeline(l_attn, "attn_qk_rope_store_forked"),
            .attn_flash_fused = try ctx.makePipeline(l_attn, "attn_flash_fused"),
            .attn_flash_forked = try ctx.makePipeline(l_attn, "attn_flash_forked"),
            .attn_flash_split = try ctx.makePipeline(l_attn, "attn_flash_split"),
            .attn_merge_gate_sums = try ctx.makePipeline(l_attn, "attn_merge_gate_sums"),
            .attn_std128_rope_store = try ctx.makePipeline(l_attn, "attn_std128_rope_store"),
            .attn_std128_flash = try ctx.makePipeline(l_attn, "attn_std128_flash"),
            .attn_std128_decode_1 = try ctx.makePipeline(l_attn, "attn_std128_decode_1"),
            .attn_qwen35_decode_1 = try ctx.makePipeline(l_attn, "attn_qwen35_decode_1"),
            .attn_std128_prefill = try ctx.makePipeline(l_attn, "attn_std128_prefill"),
            .attn_gen_rope_store = try ctx.makePipeline(l_attn, "attn_gen_rope_store"),
            .attn_gen_flash = try ctx.makePipeline(l_attn, "attn_gen_flash"),
            .mla_rms_norm_sums = try ctx.makePipeline(l_attn, "mla_rms_norm_sums"),
            .mla_q_rope = try ctx.makePipeline(l_attn, "mla_q_rope"),
            .mla_kv_a_norm_rope = try ctx.makePipeline(l_attn, "mla_kv_a_norm_rope"),
            .mla_kv_b_scatter = try ctx.makePipeline(l_attn, "mla_kv_b_scatter"),
            .mla_flash_attn = try ctx.makePipeline(l_attn, "mla_flash_attn"),
            .kv_compact_gather = try ctx.makePipeline(l_attn, "kv_compact_gather"),
            .kv_compact_scatter = try ctx.makePipeline(l_attn, "kv_compact_scatter"),
            .gu_activate_sums = try ctx.makePipeline(l_mlp, "gu_activate_sums"),
            .geglu_activate_sums = try ctx.makePipeline(l_mlp, "geglu_activate_sums"),
            .logit_softcap = try ctx.makePipeline(l_mlp, "logit_softcap"),
            .argmax_stage1 = try ctx.makePipeline(l_sample, "argmax_stage1"),
            .argmax_stage2 = try ctx.makePipeline(l_sample, "argmax_stage2"),
            .copy_u4 = try ctx.makePipeline(l_sample, "copy_u4"),
        };

        if (arch == .qwen35_hybrid) {
            const l_gdn = try ctx.compileSource(shaders.gdn_ops, .fast);
            p.gdn_lib = l_gdn;
            p.gdn_conv = try ctx.makePipeline(l_gdn, "gdn_conv");
            p.gdn_commit_history = try ctx.makePipeline(l_gdn, "gdn_commit_history");
            p.gdn_scan_1 = try ctx.makePipeline(l_gdn, "gdn_scan_1");
            p.gdn_scan_2 = try ctx.makePipeline(l_gdn, "gdn_scan_2");
            p.gdn_scan_4 = try ctx.makePipeline(l_gdn, "gdn_scan_4");
            p.gdn_scan_8 = try ctx.makePipeline(l_gdn, "gdn_scan_8");
            p.gdn_conv_batched = try ctx.makePipeline(l_gdn, "gdn_conv_batched");
            p.gdn_scan_batched = try ctx.makePipeline(l_gdn, "gdn_scan_batched");
            p.gdn_fused_step_1 = try ctx.makePipeline(l_gdn, "gdn_fused_step_1");
            p.gdn_conv_scan_split_1 = try ctx.makePipeline(l_gdn, "gdn_conv_scan_split_1");
            p.gdn_scan_record_corr = try ctx.makePipeline(l_gdn, "gdn_scan_record_corr");
            p.gdn_rewind_dual = try ctx.makePipeline(l_gdn, "gdn_rewind_dual");
        }
        if (arch == .nemotron_h or has_swiglu_moe) {
            const l_moe = try ctx.compileSource(shaders.moe, .fast);
            p.moe_lib = l_moe;
            p.moe_gate_logits = try ctx.makePipeline(l_moe, "moe_gate_logits");
            p.moe_topk_select = try ctx.makePipeline(l_moe, "moe_topk_select");
            p.moe_expert_qmv = try ctx.makePipeline(l_moe, "moe_expert_qmv");
            if (arch == .nemotron_h) {
                const l_mamba = try ctx.compileSource(shaders.mamba2, .fast);
                p.mamba_lib = l_mamba;
                p.mamba2_conv_silu = try ctx.makePipeline(l_mamba, "mamba2_conv_silu");
                p.mamba2_ssm_scan = try ctx.makePipeline(l_mamba, "mamba2_ssm_scan");
                p.mamba2_norm_gate_sums = try ctx.makePipeline(l_mamba, "mamba2_norm_gate_sums");
                p.relu2_sums = try ctx.makePipeline(l_moe, "relu2_sums");
                p.qmv_1_relu2 = try ctx.makePipeline(l_moe, "qmv_1_relu2");
                p.moe_combine_shared = try ctx.makePipeline(l_moe, "moe_combine_shared");
                p.moe_bucket_tokens = try ctx.makePipeline(l_moe, "moe_bucket_tokens");
                p.moe_expert_qmm_batched = try ctx.makePipeline(l_moe, "moe_expert_qmm_batched");
                p.moe_gather_x_sums = try ctx.makePipeline(l_moe, "moe_gather_x_sums");
            }
            if (has_swiglu_moe) {
                p.moe_swiglu_gu_qk4 = try ctx.makePipeline(l_moe, "moe_swiglu_gu_qk4");
                p.moe_swiglu_gu_affine = try ctx.makePipeline(l_moe, "moe_swiglu_gu_affine");
                p.moe_swiglu_dn_affine = try ctx.makePipeline(l_moe, "moe_swiglu_dn_affine");
                p.moe_swiglu_gu_bf16 = try ctx.makePipeline(l_moe, "moe_swiglu_gu_bf16");
                p.moe_swiglu_dn_bf16 = try ctx.makePipeline(l_moe, "moe_swiglu_dn_bf16");
                p.moe_shared_gate_scalar = try ctx.makePipeline(l_moe, "moe_shared_gate_scalar");
                p.moe_combine_swiglu = try ctx.makePipeline(l_moe, "moe_combine_swiglu");
            }
        }

        if (has_tfq3) {
            p.tfq3 = try Tfq3Pipes.compile(ctx);
        }
        if (has_tfq5) {
            p.tfq5 = try Tfq5Pipes.compile(ctx);
        }
        if (has_fitq) {
            p.fitq = try FitqPipes.compile(ctx);
        }
        if (arch == .ergo) {
            p.ergo = try ErgoPipes.compile(ctx);
        }

        return p;
    }

    pub fn deinit(self: *Pipelines) void {
        if (self.ergo) |*ep| ep.deinit();
        if (self.tfq5) |*t5| t5.deinit();
        if (self.tfq3) |*tp| tp.deinit();
        if (self.qk_16) |p| p.deinit();
        if (self.qk_32) |p| p.deinit();
        if (self.qk_48) |p| p.deinit();
        if (self.qk_64) |p| p.deinit();
        if (self.moe_expert_qk16_batched) |p| p.deinit();
        self.qmm_simd_8.deinit();
        self.qmm_simd_16.deinit();
        self.qmv_1.deinit();
        self.qmv_1_8col.deinit();
        self.qmv_1_sk2.deinit();
        self.qmv_1_narrow.deinit();
        self.qmv_1_silu_mul.deinit();
        self.qmv_1_silu_mul_sk4.deinit();
        self.qmv_1_argmax.deinit();
        self.qmv_affine_any.deinit();
        self.qmm_affine_any.deinit();
        self.bf16_linear_mv1.deinit();
        self.bf16_linear_mm.deinit();
        self.embed_lookup_any.deinit();
        self.embed_lookup.deinit();
        self.rms_norm_sums.deinit();
        self.add_rms_norm_sums.deinit();
        self.rms_norm_1_sg.deinit();
        self.rms_norm_1_wide.deinit();
        self.scale_bf16.deinit();
        self.norm_res_norm_sums.deinit();
        self.lfm2_short_conv_sums.deinit();
        self.add_bias_bf16.deinit();
        self.splice_vision_embs.deinit();
        self.gdn_norm_gate_sums.deinit();
        if (self.gdn_conv) |p| p.deinit();
        if (self.gdn_commit_history) |p| p.deinit();
        if (self.gdn_scan_1) |p| p.deinit();
        if (self.gdn_scan_2) |p| p.deinit();
        if (self.gdn_scan_4) |p| p.deinit();
        if (self.gdn_scan_8) |p| p.deinit();
        if (self.gdn_conv_batched) |p| p.deinit();
        if (self.gdn_scan_batched) |p| p.deinit();
        if (self.gdn_fused_step_1) |p| p.deinit();
        if (self.gdn_conv_scan_split_1) |p| p.deinit();
        if (self.gdn_scan_record_corr) |p| p.deinit();
        if (self.gdn_rewind_dual) |p| p.deinit();
        self.attn_qk_rope_store.deinit();
        self.attn_qk_rope_store_forked.deinit();
        self.attn_flash_fused.deinit();
        self.attn_flash_forked.deinit();
        self.attn_flash_split.deinit();
        self.attn_merge_gate_sums.deinit();
        self.attn_std128_rope_store.deinit();
        self.attn_std128_flash.deinit();
        self.attn_std128_decode_1.deinit();
        self.attn_qwen35_decode_1.deinit();
        self.attn_std128_prefill.deinit();
        self.attn_gen_rope_store.deinit();
        self.attn_gen_flash.deinit();
        self.mla_rms_norm_sums.deinit();
        self.mla_q_rope.deinit();
        self.mla_kv_a_norm_rope.deinit();
        self.mla_kv_b_scatter.deinit();
        self.mla_flash_attn.deinit();
        self.kv_compact_gather.deinit();
        self.kv_compact_scatter.deinit();
        self.gu_activate_sums.deinit();
        self.geglu_activate_sums.deinit();
        self.logit_softcap.deinit();
        self.argmax_stage1.deinit();
        self.argmax_stage2.deinit();
        self.copy_u4.deinit();
        if (self.mamba2_conv_silu) |p| p.deinit();
        if (self.mamba2_ssm_scan) |p| p.deinit();
        if (self.mamba2_norm_gate_sums) |p| p.deinit();
        if (self.moe_gate_logits) |p| p.deinit();
        if (self.moe_topk_select) |p| p.deinit();
        if (self.relu2_sums) |p| p.deinit();
        if (self.qmv_1_relu2) |p| p.deinit();
        if (self.moe_expert_qmv) |p| p.deinit();
        if (self.moe_combine_shared) |p| p.deinit();
        if (self.moe_bucket_tokens) |p| p.deinit();
        if (self.moe_expert_qmm_batched) |p| p.deinit();
        if (self.moe_gather_x_sums) |p| p.deinit();
        if (self.moe_swiglu_gu_qk4) |p| p.deinit();
        if (self.moe_swiglu_gu_affine) |p| p.deinit();
        if (self.moe_swiglu_dn_affine) |p| p.deinit();
        if (self.moe_swiglu_gu_bf16) |p| p.deinit();
        if (self.moe_swiglu_dn_bf16) |p| p.deinit();
        if (self.moe_shared_gate_scalar) |p| p.deinit();
        if (self.moe_combine_swiglu) |p| p.deinit();
        if (self.qk_m5_lib) |l| l.deinit();
        if (self.gdn_lib) |l| l.deinit();
        if (self.mamba_lib) |l| l.deinit();
        if (self.moe_lib) |l| l.deinit();
        for (self.libs) |l| l.deinit();
    }
};

pub const Options = struct {
    max_rows: u32 = 128,
    max_context: u32 = 8192,
    gu_parts: u32 = 0, // 0 = auto (4 on >=27B, 1 on smaller models)
    capture_taps: bool = false,
};

pub const PassTiming = struct {
    wall_ms: f64 = 0,
    encode_ms: f64 = 0,
};

const GdnVerifyLayout = struct {
    q_off: usize,
    k_off: usize,
    v_off: usize,
    decay_off: usize,
    mix_off: usize,
    qkv_off: usize,
    corr_off: usize,
    layer_stride: usize,
};

pub const Model = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    c: ModelConfig,
    w: ModelWeights,
    p: Pipelines,
    fence: mtl.Fence,
    max_rows: u32,
    max_context: u32,
    sums_stride: u32,
    gu_parts: u32,
    commit_every: usize,
    capture_taps: bool,

    // Scratch buffers
    scratch_bufs: std.ArrayList(Buffer) = .empty,
    tokens_buf: Buffer,
    h_buf: Buffer,
    normed_buf: Buffer,
    sums_buf: Buffer,
    proj_big_buf: Buffer,
    delta_buf: Buffer,
    act_buf: Buffer,
    gdn_scan_out_buf: Buffer,
    conv_windows_buf: Buffer,
    scan_steps_buf: Buffer,
    keep_rows_buf: Buffer,
    attn_q_buf: Buffer,
    inv_freq_buf: Buffer,
    inv_freq_local_buf: Buffer,
    positions_buf: Buffer,
    kv_slots_buf: Buffer,
    seq_lens_buf: Buffer,
    tree_masks_buf: Buffer,
    partial_acc_buf: Buffer,
    partial_ml_buf: Buffer,
    kv_tmp_k_buf: Buffer,
    kv_tmp_v_buf: Buffer,
    logits_buf: Buffer,
    argmax_val_buf: Buffer,
    argmax_idx_buf: Buffer,
    out_tok_buf: Buffer,
    out_val_buf: Buffer,

    // Per-linear-layer verify cache (holds q, k, v, decay, mix, raw qkv for fast commitKeep)
    gdn_verify_buf: Buffer,
    gdn_vl: GdnVerifyLayout,

    // Optional 5-layer hidden taps for DFlash2 drafter ([5][max_rows][hidden] bf16)
    taps_buf: ?Buffer = null,
    taps_layer_stride: usize = 0,
    ergo_tap_after: bool = false,
    diag_capture: bool = false,
    diag_l0_tot: u64 = 0,
    diag_l0_zero: u64 = 0,
    diag_l0_g4z: u64 = 0,
    diag_l0_g32z: u64 = 0,
    diag_sh_tot: u64 = 0,
    diag_sh_zero: u64 = 0,
    diag_sh_g4z: u64 = 0,
    diag_sh_g16z: u64 = 0,
    diag_sh_g32z: u64 = 0,
    diag_sh_steps: u64 = 0,
    diag_moe_layers: u64 = 0,
    diag_moe_distinct: u64 = 0,
    diag_moe_bins: [10]u64 = @splat(0),
    diag_moe_maxc: u32 = 0,
    diag_moe_tasks_256: u64 = 0,
    diag_moe_tasks_192: u64 = 0,
    diag_moe_tasks_160: u64 = 0,
    diag_moe_tasks_129: u64 = 0,
    diag_moe_tasks_128: u64 = 0,
    diag_moe_heavy_256: u64 = 0,
    diag_moe_heavy_129: u64 = 0,
    // Optional TFQ3 FWHT rotation & split-K reduction scratch (allocated only when tfq3_store != null)
    tfq3_xrot_buf: ?Buffer = null,
    tfq3_yr_buf: ?Buffer = null,
    tfq3_yr_elems: usize = 0,

    // Persistent stream state
    gdn_state_buf: Buffer,
    gdn_hist_buf: Buffer,
    gdn_hist_alt_buf: Buffer,
    k_cache_buf: Buffer,
    v_cache_buf: Buffer,
    gdn_state_stride: usize,
    gdn_hist_stride: usize,
    kv_layer_stride: usize,
    // Nemotron-H Mamba-2 & Sparse MoE persistent + scratch buffers
    mamba_state_buf: Buffer,
    mamba_hist_buf: Buffer,
    mamba_hist_alt_buf: Buffer,
    mamba_conv_out_buf: Buffer,
    mamba_ssm_out_buf: Buffer,
    moe_logits_buf: Buffer,
    moe_inds_buf: Buffer,
    moe_weights_buf: Buffer,
    moe_act_buf: Buffer,
    moe_out_buf: Buffer,
    moe_offsets_buf: Buffer,
    moe_counts_buf: Buffer,
    moe_buckets_buf: Buffer,
    moe_x_buf: Buffer,
    moe_sums_buf: Buffer,
    moe_shared_gate_buf: Buffer,
    moe_shared_out_buf: Buffer,
    // MLA scratch buffers (allocated when c.use_mla)
    mla_q_raw_buf: Buffer,
    mla_q_norm_buf: Buffer,
    mla_kv_a_buf: Buffer,
    mla_kv_lat_buf: Buffer,
    mla_kpe_buf: Buffer,
    // LiquidAI LFM2 / LFM2.5 ShortConv history state ([numShortConvLayers][l_cache - 1][hidden] bf16)
    lfm_hist_buf: Buffer,
    lfm_hist_stride: usize,
    // Amazon-FMR/Ergo FP32 residual stream, parallel FP32 expert scratch, and fixed 512+max_rows ring KV cache
    ergo_res_buf: Buffer,
    ergo_expert_f32_buf: Buffer,
    ergo_moe_xrot_buf: Buffer,
    ergo_moe_part_buf: Buffer,
    ergo_router_probs_buf: Buffer,
    ergo_router_scores_buf: Buffer,
    ergo_inv_rms_buf: Buffer,
    fitq_x_f32_buf: Buffer,
    fitq_y_f32_buf: Buffer,
    fitq_moe_h_f32_buf: Buffer,
    fitq_x_bf16_buf: Buffer,
    fitq_blk_sums_buf: Buffer,
    fitq_up_bs_packed_buf: Buffer,
    fitq_dn_blk_sums_buf: Buffer,
    fitq_sh_part_buf: Buffer,
    fitq_sh_x_f32_buf: Buffer,
    fitq_sh_x_bf16_buf: Buffer,
    fitq_sh_blk_sums_buf: Buffer,
    fitq_x_blk_sums_bf16_buf: Buffer,
    fitq_sq_part_buf: Buffer,
    fitq_task_stride: u32 = 512,
    ergo_attn_part_o_buf: Buffer,
    ergo_attn_part_ml_buf: Buffer,
    ergo_rht_x_buf: Buffer,
    ergo_sparse_meta_buf: Buffer,
    ergo_sparse_part_buf: Buffer,
    ergo_bkt_cnt_buf: Buffer,
    ergo_bkt_off_buf: Buffer,
    ergo_bkt_slots_buf: Buffer,
    ergo_local_k_buf: Buffer,
    ergo_local_v_buf: Buffer,
    ergo_local_stage_k_buf: Buffer,
    ergo_local_stage_v_buf: Buffer,
    ergo_local_ring_size: u32 = 0,
    ergo_local_stage_size: u32 = 0,
    ergo_local_hwm: u32 = 0,
    // Multi-Stream Concurrent Ergo State (lazily allocated on ensureErgoMultiStream!)
    ergo_ms_cap: u32 = 0,
    ergo_ms_local_ring_size: u32 = 544, // 512 window + 32 safety headroom for chunked delta prefill
    ergo_ms_local_stream_stride: usize = 0,
    ergo_ms_local_layer_stride: usize = 0,
    ergo_ms_local_k_buf: ?Buffer = null,
    ergo_ms_local_v_buf: ?Buffer = null,
    ergo_ms_local_bases_buf: Buffer = undefined,
    ergo_ms_global_bases_buf: Buffer = undefined,
    ergo_ms_suffix_lens_buf: Buffer = undefined,
    ergo_ms_global_kv_slots_buf: Buffer = undefined,
    ergo_ms_batch_active: bool = false,
    ergo_ms_prefix_len: u32 = 0,
    ergo_ms_max_ctx_seen: u32 = 0,
    ergo_ms_prefill_stream: ?u32 = null,
    ergo_ms_prefill_global_base: u32 = 0,
    ergo_local_kv_stride: usize = 0,
    ergo_kv_q8: bool = false,
    ergo_kv_h128: u32 = 0,
    ergo_kv_sc_off: usize = 0,
    // Multimodal VLM embedding splice state (active only during prefillWithEmbeddings)
    splice_idx_buf: Buffer,
    splice_embs_ref: ?BufferRef = null,
    mamba_state_stride: usize,
    mamba_hist_stride: usize,
    pos: u32 = 0,
    tape_capture: bool = false,
    auto_api: bool = true,
    last_timing: PassTiming = .{},

    pub const max_splits: u32 = 32;
    pub var use_qmv_1: bool = true;
    pub var use_fused_1: bool = true;
    pub var use_split_k: bool = true;

    pub fn init(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, opts: Options) !Model {
        const c = try ModelConfig.load(a, model_dir);
        var w = try ModelWeights.load(a, ctx, c, model_dir);
        errdefer w.deinit();
        var p = try Pipelines.compile(ctx, c.arch, w.tfq3_store != null, w.tfq5_store != null, w.fitq_store != null, c.moe_style == .swiglu_softmax);
        errdefer p.deinit();
        const fence = try ctx.createFence();
        errdefer fence.deinit();

        const max_rows: u32 = if (c.arch == .ergo and opts.max_rows == 128) blk: {
            if (std.c.getenv("ERGO_PREFILL_CHUNK")) |v| {
                break :blk @max(@as(u32, 32), std.fmt.parseInt(u32, std.mem.span(v), 10) catch 8192);
            }
            if (w.fitq_store != null) break :blk if (p.fitq != null and p.fitq.?.fast != null) 4096 else 256;
            break :blk if (opts.max_context >= 8192) 8192 else 4096;
        } else opts.max_rows;
        const sums_stride = ((max_rows + 15) / 16) * 16;
        const gdn_all_n = c.gdnQkvDim() + c.gdnValDim() + 2 * c.gdn_v_heads;
        const attn_qkv_n = c.maxAttnQkvOut();
        const max_proj_out = if (c.arch == .ergo)
            @max(@max(c.first_dense_intermediate_size, attn_qkv_n), c.moe_shared_intermediate_size)
        else
            @max(@max(2 * c.intermediate_size, gdn_all_n), @max(attn_qkv_n, @max(c.mambaInProjOut(), 2 * c.moe_shared_intermediate_size)));
        const max_act_dim = @max(@max(c.intermediate_size, c.gdnValDim()), @max(c.maxAttnOutDim(), @max(c.mambaInterDim(), c.moe_shared_intermediate_size)));
        const max_groups = @max(@as(usize, 1), @max(@max(c.hidden_size, max_act_dim), @max(c.q_lora_rank, c.kv_lora_rank)) / 64);
        const chunks: usize = (c.vocab_size + 1023) / 1024;

        // Per-linear-layer verify cache layout
        var vl_off: usize = 0;
        const q_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnKeyDim() * 2);
        const k_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnKeyDim() * 2);
        const v_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnValDim() * 2);
        const decay_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdn_v_heads * 4);
        const mix_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdn_v_heads * 2);
        const qkv_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnQkvDim() * 2);
        const corr_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnValDim() * 4);
        const gdn_vl = GdnVerifyLayout{
            .q_off = q_off,
            .k_off = k_off,
            .v_off = v_off,
            .decay_off = decay_off,
            .mix_off = mix_off,
            .qkv_off = qkv_off,
            .corr_off = corr_off,
            .layer_stride = vl_off,
        };

        const ergo_kv_q8: bool = (c.arch == .ergo) and blk: {
            if (std.c.getenv("ERGO_KV_Q8")) |v| {
                const s = std.mem.span(v);
                break :blk (s.len > 0 and s[0] != '0');
            }
            break :blk false;
        };
        const ergo_kv_h128: u32 = if (ergo_kv_q8) blk: {
            if (std.c.getenv("ERGO_KV_H128")) |v| {
                break :blk std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0;
            }
            break :blk 0;
        } else 0;
        const ergo_kv_i8_bytes: usize = align256(@as(usize, opts.max_context) * c.maxKvWidth());
        const ergo_kv_sc_bytes: usize = align256(@as(usize, opts.max_context) * c.num_kv_heads * 4);
        const ergo_local_ring_sz: u32 = if (c.arch == .ergo) @as(u32, @intCast(@min(c.local_attention_window + max_rows, @max(@as(usize, 1024), c.local_attention_window + 512)))) else 0;
        const ergo_local_stage_sz: u32 = if (c.arch == .ergo) @intCast(c.local_attention_window + max_rows) else 0;

        var m = Model{
            .a = a,
            .ctx = ctx,
            .c = c,
            .w = w,
            .p = p,
            .fence = fence,
            .max_rows = max_rows,
            .max_context = opts.max_context,
            .sums_stride = sums_stride,
            .gu_parts = if (opts.gu_parts != 0) opts.gu_parts else if (c.hidden_size >= 4096) 4 else 1,
            .commit_every = if (ctx.isMetal4() and c.num_layers >= 48) 8 else c.num_layers,
            .capture_taps = opts.capture_taps,
            .tokens_buf = undefined,
            .h_buf = undefined,
            .normed_buf = undefined,
            .sums_buf = undefined,
            .proj_big_buf = undefined,
            .delta_buf = undefined,
            .act_buf = undefined,
            .gdn_scan_out_buf = undefined,
            .conv_windows_buf = undefined,
            .scan_steps_buf = undefined,
            .keep_rows_buf = undefined,
            .attn_q_buf = undefined,
            .inv_freq_buf = undefined,
            .inv_freq_local_buf = undefined,
            .positions_buf = undefined,
            .kv_slots_buf = undefined,
            .seq_lens_buf = undefined,
            .tree_masks_buf = undefined,
            .partial_acc_buf = undefined,
            .partial_ml_buf = undefined,
            .kv_tmp_k_buf = undefined,
            .kv_tmp_v_buf = undefined,
            .logits_buf = undefined,
            .argmax_val_buf = undefined,
            .argmax_idx_buf = undefined,
            .out_tok_buf = undefined,
            .out_val_buf = undefined,
            .gdn_verify_buf = undefined,
            .gdn_vl = gdn_vl,
            .gdn_state_buf = undefined,
            .gdn_hist_buf = undefined,
            .gdn_hist_alt_buf = undefined,
            .k_cache_buf = undefined,
            .v_cache_buf = undefined,
            .gdn_state_stride = align256(c.gdn_v_heads * c.gdn_v_dim * c.gdn_k_dim * 4),
            .gdn_hist_stride = align256(3 * c.gdnQkvDim() * 2),
            .kv_layer_stride = if (ergo_kv_q8) (ergo_kv_i8_bytes + ergo_kv_sc_bytes) else align256(@as(usize, opts.max_context) * c.maxKvWidth() * 2),
            .mamba_state_buf = undefined,
            .mamba_hist_buf = undefined,
            .mamba_hist_alt_buf = undefined,
            .mamba_conv_out_buf = undefined,
            .mamba_ssm_out_buf = undefined,
            .moe_logits_buf = undefined,
            .moe_inds_buf = undefined,
            .moe_weights_buf = undefined,
            .moe_act_buf = undefined,
            .moe_out_buf = undefined,
            .moe_offsets_buf = undefined,
            .moe_counts_buf = undefined,
            .moe_buckets_buf = undefined,
            .moe_x_buf = undefined,
            .moe_sums_buf = undefined,
            .moe_shared_gate_buf = undefined,
            .moe_shared_out_buf = undefined,
            .mla_q_raw_buf = undefined,
            .mla_q_norm_buf = undefined,
            .mla_kv_a_buf = undefined,
            .mla_kv_lat_buf = undefined,
            .mla_kpe_buf = undefined,
            .lfm_hist_buf = undefined,
            .lfm_hist_stride = align256(@max(@as(usize, 1), c.conv_l_cache -| 1) * c.hidden_size * 2),
            .ergo_res_buf = undefined,
            .ergo_expert_f32_buf = undefined,
            .ergo_moe_xrot_buf = undefined,
            .ergo_moe_part_buf = undefined,
            .ergo_router_probs_buf = undefined,
            .ergo_router_scores_buf = undefined,
            .ergo_inv_rms_buf = undefined,
            .fitq_x_f32_buf = undefined,
            .fitq_y_f32_buf = undefined,
            .fitq_moe_h_f32_buf = undefined,
            .fitq_x_bf16_buf = undefined,
            .fitq_blk_sums_buf = undefined,
            .fitq_up_bs_packed_buf = undefined,
            .fitq_dn_blk_sums_buf = undefined,
            .fitq_sh_part_buf = undefined,
            .fitq_sh_x_f32_buf = undefined,
            .fitq_sh_x_bf16_buf = undefined,
            .fitq_sh_blk_sums_buf = undefined,
            .fitq_x_blk_sums_bf16_buf = undefined,
            .fitq_sq_part_buf = undefined,
            .ergo_attn_part_o_buf = undefined,
            .ergo_attn_part_ml_buf = undefined,
            .ergo_rht_x_buf = undefined,
            .ergo_sparse_meta_buf = undefined,
            .ergo_sparse_part_buf = undefined,
            .ergo_bkt_cnt_buf = undefined,
            .ergo_bkt_off_buf = undefined,
            .ergo_bkt_slots_buf = undefined,
            .ergo_local_k_buf = undefined,
            .ergo_local_v_buf = undefined,
            .ergo_local_stage_k_buf = undefined,
            .ergo_local_stage_v_buf = undefined,
            .ergo_local_ring_size = ergo_local_ring_sz,
            .ergo_local_stage_size = ergo_local_stage_sz,
            .ergo_local_kv_stride = if (c.arch == .ergo) align256(@as(usize, ergo_local_ring_sz) * c.kvProjOut() * 2) else 0,
            .ergo_kv_q8 = ergo_kv_q8,
            .ergo_kv_h128 = ergo_kv_h128,
            .ergo_kv_sc_off = if (ergo_kv_q8) ergo_kv_i8_bytes else 0,
            .splice_idx_buf = undefined,
            .mamba_state_stride = align256(c.mamba_num_heads * c.mamba_head_dim * c.ssm_state_size * 4),
            .mamba_hist_stride = align256(3 * c.mambaConvDim() * 2),
        };
        errdefer m.freeScratch();

        m.tokens_buf = try m.allocScratch(max_rows * 4);
        m.h_buf = try m.allocScratch(@as(usize, max_rows) * c.hidden_size * 2);
        m.normed_buf = try m.allocScratch(@as(usize, max_rows) * c.hidden_size * 2);
        m.sums_buf = try m.allocScratch(max_groups * sums_stride * 4);
        m.proj_big_buf = try m.allocScratch(@as(usize, max_rows) * max_proj_out * 2);
        m.delta_buf = try m.allocScratch(@as(usize, max_rows) * c.hidden_size * 2);
        m.act_buf = try m.allocScratch(@as(usize, max_rows) * max_act_dim * 2);

        m.gdn_scan_out_buf = try m.allocScratch(@max(@as(usize, 256), @as(usize, max_rows) * c.gdnValDim() * 2));
        m.conv_windows_buf = try m.allocScratch(@as(usize, max_rows) * 16);
        m.scan_steps_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.keep_rows_buf = try m.allocScratch(@as(usize, max_rows) * 4);

        const rope_pairs = @max(@as(usize, 32), @max(c.rope_dims / 2, c.maxHeadDim() / 2));
        const local_rope_pairs = @max(@as(usize, 32), c.head_dim / 2);
        m.attn_q_buf = try m.allocScratch(@as(usize, max_rows) * c.maxAttnOutDim() * 2);
        m.inv_freq_buf = try m.allocScratch(rope_pairs * 4);
        m.inv_freq_local_buf = try m.allocScratch(local_rope_pairs * 4);
        m.positions_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.kv_slots_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.seq_lens_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.tree_masks_buf = try m.allocScratch(@as(usize, max_rows) * 16);
        m.partial_acc_buf = try m.allocScratch(@as(usize, max_splits) * c.maxAttnOutDim() * 4);
        m.partial_ml_buf = try m.allocScratch(@as(usize, max_splits) * c.num_heads * 8);
        m.kv_tmp_k_buf = try m.allocScratch(@as(usize, max_rows) * c.maxKvWidth() * 2);
        m.kv_tmp_v_buf = try m.allocScratch(@as(usize, max_rows) * c.maxKvWidth() * 2);

        // Batched logits & argmax buffers (large enough for fused qmv_1_argmax vocab tiles too)
        const argmax_slots = @max(@as(usize, max_rows) * chunks, w.lm_head.tiles32());
        const logit_cap_rows: usize = if (c.arch == .ergo) @min(@as(usize, max_rows), 32) else @as(usize, max_rows);
        m.logits_buf = try m.allocScratch(logit_cap_rows * c.vocab_size * 2);
        m.argmax_val_buf = try m.allocScratch(argmax_slots * 4);
        m.argmax_idx_buf = try m.allocScratch(argmax_slots * 4);
        m.out_tok_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.out_val_buf = try m.allocScratch(@as(usize, max_rows) * 4);

        const n_lin = c.numLinearLayers();
        const n_full = if (c.arch == .ergo) c.numErgoGlobalLayers() else c.numFullLayers();
        m.gdn_verify_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * gdn_vl.layer_stride));
        m.gdn_state_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * m.gdn_state_stride));
        m.gdn_hist_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * m.gdn_hist_stride));
        m.gdn_hist_alt_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * m.gdn_hist_stride));
        m.k_cache_buf = try m.allocScratch(@max(@as(usize, 256), n_full * m.kv_layer_stride));
        m.v_cache_buf = try m.allocScratch(@max(@as(usize, 256), n_full * m.kv_layer_stride));

        const n_mamba = c.numMambaLayers();
        const is_nem = (c.arch == .nemotron_h);
        const is_ergo = (c.arch == .ergo);
        const has_moe_any = is_nem or is_ergo or (c.moe_style == .swiglu_softmax);
        m.mamba_state_buf = try m.allocScratch(@max(@as(usize, 256), n_mamba * m.mamba_state_stride));
        m.mamba_hist_buf = try m.allocScratch(@max(@as(usize, 256), n_mamba * m.mamba_hist_stride));
        m.mamba_hist_alt_buf = try m.allocScratch(@max(@as(usize, 256), n_mamba * m.mamba_hist_stride));
        m.mamba_conv_out_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem) @as(usize, max_rows) * c.mambaConvDim() * 2 else 0));
        m.mamba_ssm_out_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem) @as(usize, max_rows) * c.mambaInterDim() * 2 else 0));
        m.moe_logits_buf = try m.allocScratch(@max(@as(usize, 256), if (has_moe_any and !is_ergo) @as(usize, max_rows) * c.n_routed_experts * 4 else 0));
        m.moe_inds_buf = try m.allocScratch(@max(@as(usize, 256), if (has_moe_any) @as(usize, max_rows) * c.num_experts_per_tok * 4 else 0));
        m.moe_weights_buf = try m.allocScratch(@max(@as(usize, 256), if (has_moe_any) @as(usize, max_rows) * c.num_experts_per_tok * 4 else 0));
        const fitq_v14_lean = (w.fitq_store != null) and is_ergo and (p.fitq != null and p.fitq.?.fast != null) and (c.moe_intermediate_size <= 4096 and c.hidden_size == 8192) and (std.c.getenv("ERGO_FITQ_NO_I8_PREFILL") == null) and (fitqEnvU32("ERGO_FITQ_V14_PP", 1) != 0);
        const moe_act_bytes: usize = if (!has_moe_any) 0 else if (fitq_v14_lean) @max((@as(usize, max_rows) * c.num_experts_per_tok + 128) * c.moe_intermediate_size, @as(usize, 128) * c.num_experts_per_tok * c.moe_intermediate_size * 2) else (@as(usize, max_rows) * c.num_experts_per_tok + 128) * c.moe_intermediate_size * 2;
        m.moe_act_buf = try m.allocScratch(@max(@as(usize, 256), moe_act_bytes));
        m.moe_out_buf = try m.allocScratch(@max(@as(usize, 256), if (has_moe_any and !is_ergo) @as(usize, max_rows) * c.num_experts_per_tok * c.hidden_size * 2 else 0));
        m.moe_offsets_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem) c.n_routed_experts * 4 else 0));
        m.moe_counts_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem) c.n_routed_experts * 4 else 0));
        m.moe_buckets_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem) @as(usize, max_rows) * c.num_experts_per_tok * 4 else 0));
        const max_moe_slots: usize = if (is_nem) @as(usize, max_rows) * c.num_experts_per_tok else 0;
        const max_moe_sums_stride: usize = ((max_moe_slots + 15) / 16) * 16;
        const max_moe_g: usize = @max(c.hidden_size, c.moe_intermediate_size) / 64;
        m.moe_x_buf = try m.allocScratch(@max(@as(usize, 256), max_moe_slots * c.hidden_size * 2));
        m.moe_sums_buf = try m.allocScratch(@max(@as(usize, 256), max_moe_g * max_moe_sums_stride * 4));
        m.moe_shared_gate_buf = try m.allocScratch(@max(@as(usize, 256), @as(usize, max_rows) * 4));
        m.moe_shared_out_buf = try m.allocScratch(@max(@as(usize, 256), if ((c.moe_style == .swiglu_softmax or is_ergo) and c.has_shared_expert) @as(usize, max_rows) * c.hidden_size * 2 else 0));
        m.mla_q_raw_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla and c.q_lora_rank > 0) @as(usize, max_rows) * c.q_lora_rank * 2 else 0));
        m.mla_q_norm_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla and c.q_lora_rank > 0) @as(usize, max_rows) * c.q_lora_rank * 2 else 0));
        m.mla_kv_a_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla) @as(usize, max_rows) * c.mlaKvAOut() * 2 else 0));
        m.mla_kv_lat_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla) @as(usize, max_rows) * c.kv_lora_rank * 2 else 0));
        m.mla_kpe_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla) @as(usize, max_rows) * c.qk_rope_head_dim * 2 else 0));
        m.lfm_hist_buf = try m.allocScratch(@max(@as(usize, 256), c.numShortConvLayers() * m.lfm_hist_stride));
        m.ergo_res_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, max_rows) * c.hidden_size * 4 else 0));
        const ef32_rows: usize = if (fitq_v14_lean) @min(@as(usize, max_rows), 128) else @as(usize, max_rows);
        m.ergo_expert_f32_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) ef32_rows * c.num_experts_per_tok * c.hidden_size * 4 else 0));
        m.ergo_moe_xrot_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) (@as(usize, max_rows) * c.num_experts_per_tok + 128) * c.hidden_size * 2 else 0));
        m.ergo_moe_part_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, 16) * c.num_experts_per_tok * 8 * c.hidden_size * 4 else 0));
        m.ergo_router_probs_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, max_rows) * c.n_routed_experts * 4 else 0));
        m.ergo_router_scores_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, max_rows) * c.n_routed_experts * 4 else 0));
        m.ergo_inv_rms_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, max_rows) * c.num_experts_per_tok * 4 else 0));
        const has_fitq = w.fitq_store != null;
        const fitq_pad_rows: usize = @as(usize, max_rows) + 256;
        const fitq_x_bytes: usize = if (!has_fitq) 256 else if (fitq_v14_lean) @max(@as(usize, max_rows) * @max(c.first_dense_intermediate_size, c.hidden_size) * 4, @as(usize, 128) * c.num_experts_per_tok * c.moe_intermediate_size * 4) else @max(fitq_pad_rows * @max(c.first_dense_intermediate_size, c.hidden_size) * 4, (@as(usize, max_rows) * c.num_experts_per_tok + 128) * c.moe_intermediate_size * 4);
        const fitq_y_bytes: usize = if (has_fitq) @max(fitq_x_bytes, @as(usize, 32) * c.vocab_size * 4) else 256;
        const fitq_h_bytes: usize = if (has_fitq) (@as(usize, max_rows) * c.num_experts_per_tok + 128) * c.hidden_size * 4 else 256;
        m.fitq_x_f32_buf = try m.allocScratch(fitq_x_bytes);
        m.fitq_y_f32_buf = try m.allocScratch(fitq_y_bytes);
        m.fitq_moe_h_f32_buf = try m.allocScratch(fitq_h_bytes);
        m.fitq_x_bf16_buf = try m.allocScratch(if (has_fitq) fitq_pad_rows * @max(c.first_dense_intermediate_size, c.hidden_size) * 2 else 256);
        m.fitq_blk_sums_buf = try m.allocScratch(if (has_fitq) @max(fitq_pad_rows * 32, (@as(usize, max_rows) * c.num_experts_per_tok + 128) * 8) * 4 else 256);
        m.fitq_up_bs_packed_buf = try m.allocScratch(if (has_fitq) (@as(usize, max_rows) * c.num_experts_per_tok + 128) * 8 * 4 else 256);
        m.fitq_dn_blk_sums_buf = try m.allocScratch(if (has_fitq) (@as(usize, max_rows) * c.num_experts_per_tok + 128) * 4 * 4 else 256);
        m.fitq_sh_part_buf = try m.allocScratch(if (has_fitq and is_ergo) @as(usize, 16) * 16 * @max(c.hidden_size, 8192) * 4 else 256);
        m.fitq_sh_x_f32_buf = try m.allocScratch(if (has_fitq and is_ergo) @as(usize, 32) * @max(c.hidden_size, 8192) * 4 else 256);
        m.fitq_sh_x_bf16_buf = try m.allocScratch(if (has_fitq and is_ergo) @as(usize, 32) * @max(c.hidden_size, 8192) * 2 else 256);
        m.fitq_sh_blk_sums_buf = try m.allocScratch(if (has_fitq and is_ergo) @as(usize, 32) * 16 * 4 else 256);
        m.fitq_x_blk_sums_bf16_buf = try m.allocScratch(if (has_fitq and is_ergo) @as(usize, 32) * 16 * 4 else 256);
        m.fitq_sq_part_buf = try m.allocScratch(if (has_fitq and is_ergo) @max(@as(usize, 65536), @as(usize, 16) * c.num_experts_per_tok * 64 * 4 + 32768) else 256);
        m.fitq_task_stride = @max(@as(u32, 512), @as(u32, @intCast((@as(usize, max_rows) * c.num_experts_per_tok + 31) / 32 + c.n_routed_experts + 64)));
        // Sized for 16*64*64 (32 MiB) -> covers rows=1 up to sp_k=128 AND rows=16 up to sp_k=64!
        m.ergo_attn_part_o_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, 16) * c.num_heads * 64 * c.head_dim * 4 else 0));
        m.ergo_attn_part_ml_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, 16) * c.num_heads * 64 * 2 * 4 else 0));
        m.ergo_rht_x_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, 64) * @max(c.hidden_size, c.first_dense_intermediate_size) * 2 else 0));
        m.ergo_sparse_meta_buf = try m.allocScratch(if (is_ergo) 256 * 1024 else 256);
        m.ergo_sparse_part_buf = try m.allocScratch(if (is_ergo) 32 * @max(c.hidden_size, 8192) * 4 else 256);
        m.ergo_bkt_cnt_buf = try m.allocScratch(@max(@as(usize, 1024), if (is_ergo) c.n_routed_experts * 4 else 0));
        const fitq_tstride5: usize = @max(@as(usize, 256), (@as(usize, max_rows) * c.num_experts_per_tok + 191) / 192 + 64);
        m.ergo_bkt_off_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @max(@max((@as(usize, max_rows) * c.num_experts_per_tok + c.n_routed_experts * 4 + 256) * 12, @as(usize, 8) * m.fitq_task_stride * 12), @as(usize, 40) * fitq_tstride5 * 12) else 0));
        m.ergo_bkt_slots_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, max_rows) * c.num_experts_per_tok * 4 else 0));
        const n_ergo_local = c.numErgoLocalLayers();
        m.ergo_local_k_buf = try m.allocScratch(@max(@as(usize, 256), n_ergo_local * m.ergo_local_kv_stride));
        m.ergo_local_v_buf = try m.allocScratch(@max(@as(usize, 256), n_ergo_local * m.ergo_local_kv_stride));
        const local_stage_bytes: usize = if (is_ergo) align256(@as(usize, ergo_local_stage_sz) * c.kvProjOut() * 2) else 0;
        m.ergo_local_stage_k_buf = try m.allocScratch(@max(@as(usize, 256), local_stage_bytes));
        m.ergo_local_stage_v_buf = try m.allocScratch(@max(@as(usize, 256), local_stage_bytes));
        m.splice_idx_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.ergo_ms_local_bases_buf = try m.allocScratch(256);
        m.ergo_ms_global_bases_buf = try m.allocScratch(256);
        m.ergo_ms_suffix_lens_buf = try m.allocScratch(256);
        m.ergo_ms_global_kv_slots_buf = try m.allocScratch(256);

        if (opts.capture_taps) {
            m.taps_layer_stride = align256(@as(usize, max_rows) * c.hidden_size * 2);
            m.taps_buf = try m.allocScratch(tap_layers.len * m.taps_layer_stride);
        }

        if (m.w.tfq3_store != null) {
            const max_tfq3_k = @max(c.hidden_size, max_act_dim);
            m.tfq3_xrot_buf = try m.allocScratch(@as(usize, max_rows) * max_tfq3_k * 2);
            const max_yr_n: usize = @max(@as(usize, 4096), @min(max_proj_out, 16384));
            m.tfq3_yr_elems = 8 * 4 * max_yr_n;
            m.tfq3_yr_buf = try m.allocScratch(m.tfq3_yr_elems * 4);
        }

        // Precompute exact f64 RoPE inverse frequencies (default / Llama 3 piecewise / linear / YaRN / Gemma 3-4 dual & proportional RoPE)
        const inv_f = m.inv_freq_buf.slice(f32, rope_pairs);
        if (c.is_gemma4) {
            const gdim: f64 = @floatFromInt(c.maxHeadDim());
            const g_rot_pairs: usize = @intFromFloat(@round(gdim * c.global_partial_rotary / 2.0));
            for (0..rope_pairs) |i| {
                if (i < g_rot_pairs) {
                    const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / gdim;
                    inv_f[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, exp_arg));
                } else {
                    inv_f[i] = 0.0; // Proportional RoPE leaves unrotated pairs unchanged!
                }
            }
        } else {
            const rdims: f64 = @floatFromInt(@max(@as(usize, 2), c.rope_dims));
            for (0..rope_pairs) |i| {
                const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / rdims;
                var freq = 1.0 / std.math.pow(f64, c.rope_theta, exp_arg);
                switch (c.rope_type) {
                    .default => {},
                    .linear => freq /= c.rope_factor,
                    .llama3 => {
                        const wavelen = 2.0 * std.math.pi / freq;
                        const low_wl = c.rope_orig_max_pos / c.rope_low_freq_factor;
                        const high_wl = c.rope_orig_max_pos / c.rope_high_freq_factor;
                        if (wavelen > low_wl) {
                            freq /= c.rope_factor;
                        } else if (wavelen >= high_wl) {
                            const smooth = (c.rope_orig_max_pos / wavelen - c.rope_low_freq_factor) /
                                (c.rope_high_freq_factor - c.rope_low_freq_factor);
                            freq = (1.0 - smooth) * (freq / c.rope_factor) + smooth * freq;
                        }
                    },
                    .yarn => {
                        // Standard HF / DeepSeek YaRN correction range in dimension index space
                        const cd_low = (rdims * @log(c.rope_orig_max_pos / (c.rope_beta_fast * 2.0 * std.math.pi))) / (2.0 * @log(c.rope_theta));
                        const cd_high = (rdims * @log(c.rope_orig_max_pos / (c.rope_beta_slow * 2.0 * std.math.pi))) / (2.0 * @log(c.rope_theta));
                        const low_d = @max(@as(f64, 0.0), @floor(cd_low));
                        var high_d = @min(rdims - 1.0, @ceil(cd_high));
                        if (low_d == high_d) high_d += 0.001;
                        const lin = std.math.clamp((@as(f64, @floatFromInt(i)) - low_d) / (high_d - low_d), 0.0, 1.0);
                        const mask = 1.0 - lin;
                        freq = freq * ((1.0 - mask) / c.rope_factor + mask);
                    },
                }
                inv_f[i] = @floatCast(freq);
            }
        }
        // Local sliding-window RoPE inverse frequencies (Gemma 3 & Gemma 4)
        const inv_f_loc = m.inv_freq_local_buf.slice(f32, local_rope_pairs);
        const ldims: f64 = @floatFromInt(@max(@as(usize, 2), c.head_dim));
        for (0..local_rope_pairs) |i| {
            const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / ldims;
            inv_f_loc[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_local_theta, exp_arg));
        }

        ctx.commitResidency();
        m.reset();
        return m;
    }

    pub fn deinit(self: *Model) void {
        self.freeScratch();
        self.fence.deinit();
        self.p.deinit();
        self.w.deinit();
    }

    fn allocScratch(self: *Model, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(len);
        try self.scratch_bufs.append(self.a, b);
        return b;
    }

    fn freeScratch(self: *Model) void {
        for (self.scratch_bufs.items) |b| b.deinit();
        self.scratch_bufs.deinit(self.a);
    }

    pub fn reset(self: *Model) void {
        @memset(self.gdn_state_buf.ptr[0..self.gdn_state_buf.len], 0);
        @memset(self.gdn_hist_buf.ptr[0..self.gdn_hist_buf.len], 0);
        @memset(self.gdn_hist_alt_buf.ptr[0..self.gdn_hist_alt_buf.len], 0);
        if (self.c.arch == .nemotron_h) {
            @memset(self.mamba_state_buf.ptr[0..self.mamba_state_buf.len], 0);
            @memset(self.mamba_hist_buf.ptr[0..self.mamba_hist_buf.len], 0);
            @memset(self.mamba_hist_alt_buf.ptr[0..self.mamba_hist_alt_buf.len], 0);
        }
        if (self.c.is_lfm) {
            @memset(self.lfm_hist_buf.ptr[0..self.lfm_hist_buf.len], 0);
        }
        self.pos = 0;
        self.ergo_local_hwm = 0;
    }

    /// Returns true iff Ergo global + 48 local SWA ring KV caches are 100% intact for rewinding to `new_pos`.
    pub fn canRewindErgo(self: *const Model, new_pos: u32) bool {
        if (self.c.arch != .ergo or new_pos == 0 or new_pos > self.pos) return false;
        const w_local: u32 = @intCast(self.c.local_attention_window);
        return (self.ergo_local_hwm -| self.ergo_local_ring_size) <= (new_pos -| w_local);
    }

    pub fn rewindErgo(self: *Model, new_pos: u32) !void {
        if (!self.canRewindErgo(new_pos)) return error.CannotRewind;
        self.pos = new_pos;
    }

    /// Lazily allocate per-stream local SWA KV rings (48 local layers x cap x 544 slots ~ 102 MiB/stream).
    /// Global KV layers reuse Model's primary k_cache_buf / v_cache_buf with zero extra allocation!
    pub fn ensureErgoMultiStream(self: *Model, cap: u32) !void {
        if (self.c.arch != .ergo) return error.UnsupportedArch;
        const need = @max(@as(u32, 1), @min(cap, 16));
        if (self.ergo_ms_cap >= need and self.ergo_ms_local_k_buf != null) return;
        const n_local = self.c.numErgoLocalLayers();
        const stream_stride = align256(@as(usize, self.ergo_ms_local_ring_size) * self.c.kvProjOut() * 2);
        const layer_stride = stream_stride * @as(usize, need);
        const k_buf = try self.allocScratch(n_local * layer_stride);
        const v_buf = try self.allocScratch(n_local * layer_stride);
        self.ctx.commitResidency();
        self.ergo_ms_local_k_buf = k_buf;
        self.ergo_ms_local_v_buf = v_buf;
        self.ergo_ms_local_stream_stride = stream_stride;
        self.ergo_ms_local_layer_stride = layer_stride;
        self.ergo_ms_cap = need;
    }

    /// Copy trailing min(prefix_len, 512) local KV slots from primary single-stream ring into streams 0..n_streams-1 (< 0.5 ms!).
    pub fn forkErgoLocalRings(self: *Model, n_streams: u32, prefix_len: u32) !void {
        try self.ensureErgoMultiStream(n_streams);
        if (prefix_len == 0) return;
        const ep = self.p.ergo.?;
        const n_local = self.c.numErgoLocalLayers();
        const w_local: u32 = @intCast(self.c.local_attention_window);
        const n_copy: u32 = @min(prefix_len, w_local);
        const pos_start: u32 = prefix_len - n_copy;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(ep.local_kv_copy);
        for (0..n_local) |li| {
            const src_k = self.ergo_local_k_buf.view(li * self.ergo_local_kv_stride);
            const src_v = self.ergo_local_v_buf.view(li * self.ergo_local_kv_stride);
            for (0..n_streams) |sid| {
                const dst_off = li * self.ergo_ms_local_layer_stride + sid * self.ergo_ms_local_stream_stride;
                enc.setRef(src_k, 0);
                enc.setRef(src_v, 1);
                enc.setRef(self.ergo_ms_local_k_buf.?.view(dst_off), 2);
                enc.setRef(self.ergo_ms_local_v_buf.?.view(dst_off), 3);
                enc.setValue(ErgoLocalCopyParams{
                    .pos_start = pos_start,
                    .count = n_copy,
                    .src_ring = self.ergo_local_ring_size,
                    .dst_ring = self.ergo_ms_local_ring_size,
                    .kv_width = @intCast(self.c.kvProjOut()),
                }, 4);
                enc.dispatchGroups(.{ .width = n_copy, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }
        enc.end();
        cb.commit();
        try self.ctx.waitIdle();
    }

    /// Copy single-stream local KV ring into one multi-stream slot (used when promoting an active single client into batching!).
    pub fn copySingleLocalToStream(self: *Model, sid: u32, cur_pos: u32) !void {
        try self.ensureErgoMultiStream(sid + 1);
        if (cur_pos == 0) return;
        const ep = self.p.ergo.?;
        const n_local = self.c.numErgoLocalLayers();
        const w_local: u32 = @intCast(self.c.local_attention_window);
        const n_copy: u32 = @min(cur_pos, w_local);
        const pos_start: u32 = cur_pos - n_copy;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(ep.local_kv_copy);
        for (0..n_local) |li| {
            const src_k = self.ergo_local_k_buf.view(li * self.ergo_local_kv_stride);
            const src_v = self.ergo_local_v_buf.view(li * self.ergo_local_kv_stride);
            const dst_off = li * self.ergo_ms_local_layer_stride + @as(usize, sid) * self.ergo_ms_local_stream_stride;
            enc.setRef(src_k, 0);
            enc.setRef(src_v, 1);
            enc.setRef(self.ergo_ms_local_k_buf.?.view(dst_off), 2);
            enc.setRef(self.ergo_ms_local_v_buf.?.view(dst_off), 3);
            enc.setValue(ErgoLocalCopyParams{
                .pos_start = pos_start,
                .count = n_copy,
                .src_ring = self.ergo_local_ring_size,
                .dst_ring = self.ergo_ms_local_ring_size,
                .kv_width = @intCast(self.c.kvProjOut()),
            }, 4);
            enc.dispatchGroups(.{ .width = n_copy, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.end();
        cb.commit();
        try self.ctx.waitIdle();
    }

    /// Prefill `tokens` into stream `sid` starting at logical `start_pos` with global KV slot base `global_base`.
    /// When `prefix_len == 0`, runs full-speed M5 NAX chunked prefill (up to max_rows = 1024 tokens/chunk!).
    /// When `prefix_len > 0` (/v1/stream-parallel delta), runs batched chunks of <= 16 attending to [0..prefix_len) + suffix.
    pub fn prefillErgoStream(
        self: *Model,
        sid: u32,
        tokens: []const u32,
        start_pos: u32,
        global_base: u32,
        prefix_len: u32,
        want_logits: bool,
    ) !void {
        if (tokens.len == 0) return;
        try self.ensureErgoMultiStream(sid + 1);
        const saved_pos = self.pos;
        defer {
            self.pos = saved_pos;
            self.ergo_ms_prefill_stream = null;
            self.ergo_ms_prefill_global_base = 0;
            self.ergo_ms_batch_active = false;
        }

        if (prefix_len == 0) {
            var off: usize = 0;
            var cur_pos: u32 = start_pos;
            while (off < tokens.len) {
                const chunk: u32 = @intCast(@min(tokens.len - off, self.max_rows));
                const is_last = (off + chunk == tokens.len);
                const t_s = nowMs();
                const tbuf = self.tokens_buf.slice(u32, chunk);
                const pbuf = self.positions_buf.slice(u32, chunk);
                const kbuf = self.kv_slots_buf.slice(u32, chunk);
                const sbuf = self.seq_lens_buf.slice(u32, chunk);
                for (0..chunk) |i| {
                    const p_i: u32 = cur_pos + @as(u32, @intCast(i));
                    tbuf[i] = tokens[off + i];
                    pbuf[i] = p_i;
                    kbuf[i] = p_i;
                    sbuf[i] = p_i + 1;
                }
                self.pos = cur_pos;
                self.ergo_ms_prefill_stream = sid;
                self.ergo_ms_prefill_global_base = global_base;
                try self.executeErgo(chunk, is_last and want_logits, false, false, t_s);
                off += chunk;
                cur_pos += chunk;
            }
        } else {
            var off: usize = 0;
            var cur_pos: u32 = start_pos;
            const ring_sz = self.ergo_ms_local_ring_size;
            while (off < tokens.len) {
                const chunk: u32 = @intCast(@min(tokens.len - off, 16));
                const is_last = (off + chunk == tokens.len);
                const t_s = nowMs();
                const tbuf = self.tokens_buf.slice(u32, chunk);
                const pbuf = self.positions_buf.slice(u32, chunk);
                const lkbuf = self.kv_slots_buf.slice(u32, chunk);
                const sbuf = self.seq_lens_buf.slice(u32, chunk);
                const lbase = self.ergo_ms_local_bases_buf.slice(u32, chunk);
                const gslots = self.ergo_ms_global_kv_slots_buf.slice(u32, chunk);
                const gbase = self.ergo_ms_global_bases_buf.slice(u32, chunk);
                const slens = self.ergo_ms_suffix_lens_buf.slice(u32, chunk);
                for (0..chunk) |i| {
                    const p_i: u32 = cur_pos + @as(u32, @intCast(i));
                    const suf_i: u32 = p_i - prefix_len;
                    tbuf[i] = tokens[off + i];
                    pbuf[i] = p_i;
                    lkbuf[i] = sid * ring_sz + (p_i % ring_sz);
                    sbuf[i] = p_i + 1;
                    lbase[i] = sid * ring_sz;
                    gslots[i] = global_base + suf_i;
                    gbase[i] = global_base;
                    slens[i] = suf_i + 1;
                }
                self.ergo_ms_batch_active = true;
                self.ergo_ms_prefix_len = prefix_len;
                self.ergo_ms_max_ctx_seen = cur_pos + chunk;
                try self.executeErgo(chunk, is_last and want_logits, false, false, t_s);
                off += chunk;
                cur_pos += chunk;
            }
        }
    }

    /// Execute ONE lockstep multi-stream decode step across `B = tokens.len` (1..16) active Ergo streams!
    /// Populates logits_buf[0..B, vocab] and out_tok_buf[0..B] in ONE single batched GPU forward pass.
    pub fn stepErgoBatched(
        self: *Model,
        tokens: []const u32,
        stream_ids: []const u32,
        positions: []const u32,
        global_bases: []const u32,
        suffix_lens: []const u32,
        prefix_len: u32,
    ) !void {
        const b: u32 = @intCast(tokens.len);
        if (b == 0 or b > 16) return error.BatchTooLarge;
        var max_sid: u32 = 0;
        var max_ctx: u32 = 0;
        for (0..b) |r| {
            if (stream_ids[r] > max_sid) max_sid = stream_ids[r];
            const c_r = prefix_len + suffix_lens[r];
            if (c_r > max_ctx) max_ctx = c_r;
        }
        try self.ensureErgoMultiStream(max_sid + 1);

        const ring_sz = self.ergo_ms_local_ring_size;
        const tbuf = self.tokens_buf.slice(u32, b);
        const pbuf = self.positions_buf.slice(u32, b);
        const lkbuf = self.kv_slots_buf.slice(u32, b);
        const sbuf = self.seq_lens_buf.slice(u32, b);
        const lbase = self.ergo_ms_local_bases_buf.slice(u32, b);
        const gslots = self.ergo_ms_global_kv_slots_buf.slice(u32, b);
        const gbase = self.ergo_ms_global_bases_buf.slice(u32, b);
        const slens = self.ergo_ms_suffix_lens_buf.slice(u32, b);
        for (0..b) |r| {
            const sid = stream_ids[r];
            const pos_r = positions[r];
            tbuf[r] = tokens[r];
            pbuf[r] = pos_r;
            lkbuf[r] = sid * ring_sz + (pos_r % ring_sz);
            sbuf[r] = pos_r + 1;
            lbase[r] = sid * ring_sz;
            gslots[r] = global_bases[r] + (suffix_lens[r] - 1);
            gbase[r] = global_bases[r];
            slens[r] = suffix_lens[r];
        }

        const t_s = nowMs();
        self.ergo_ms_batch_active = true;
        self.ergo_ms_prefix_len = prefix_len;
        self.ergo_ms_max_ctx_seen = max_ctx;
        defer self.ergo_ms_batch_active = false;
        try self.executeErgo(b, true, true, false, t_s);
    }

    pub fn logitsRowBf16(self: *const Model, row: usize) []const u16 {
        const v = self.c.vocab_size;
        return self.logits_buf.slice(u16, (row + 1) * v)[row * v .. (row + 1) * v];
    }

    pub fn argmaxRowToken(self: *const Model, row: usize) u32 {
        return self.out_tok_buf.slice(u32, row + 1)[row];
    }

    /// Compact pageable host-RAM snapshot of Ergo's 16 global KV layers + active 512..768 local SWA window.
    /// Zero wired GPU memory cost; restores any 32K session in ~5 ms instead of ~30s re-prefill!
    pub const ErgoModelSnapshot = struct {
        pos: u32,
        local_start: u32,
        local_len: u32,
        n_global: usize,
        n_local: usize,
        n_kv_heads: usize,
        head_dim: usize,
        row_bytes: usize,
        is_q8: bool,
        h128_mode: u32,
        data: []u8,

        pub fn deinit(self: *ErgoModelSnapshot, alloc: std.mem.Allocator) void {
            if (self.data.len > 0) alloc.free(self.data);
            self.data = &.{};
        }
    };

    fn copyGlobalLayersWorker(
        is_export: bool,
        is_q8: bool,
        k_buf: [*]u8,
        v_buf: [*]u8,
        kv_layer_stride: usize,
        kv_sc_off: usize,
        max_ctx: usize,
        n_kv_heads: usize,
        head_dim: usize,
        snap_data: [*]u8,
        snap_pos: usize,
        copy_pos: usize,
        n_global: usize,
        gi_start: usize,
        gi_end: usize,
    ) void {
        const elem_bytes: usize = if (is_q8) 1 else 2;
        const head_snap_data: usize = snap_pos * head_dim * elem_bytes;
        const head_copy_data: usize = copy_pos * head_dim * elem_bytes;
        const head_snap_sc: usize = if (is_q8) snap_pos * 4 else 0;
        const head_copy_sc: usize = if (is_q8) copy_pos * 4 else 0;
        const g_layer_snap: usize = n_kv_heads * (head_snap_data + head_snap_sc);
        const k_snap_base: usize = 0;
        const v_snap_base: usize = n_global * g_layer_snap;

        for (gi_start..gi_end) |gi| {
            const lk = k_buf + gi * kv_layer_stride;
            const lv = v_buf + gi * kv_layer_stride;
            const sk = snap_data + k_snap_base + gi * g_layer_snap;
            const sv = snap_data + v_snap_base + gi * g_layer_snap;
            for (0..n_kv_heads) |kh| {
                const dev_d_off = kh * max_ctx * head_dim * elem_bytes;
                const snp_d_off = kh * head_snap_data;
                if (is_export) {
                    @memcpy(sk[snp_d_off..][0..head_copy_data], lk[dev_d_off..][0..head_copy_data]);
                    @memcpy(sv[snp_d_off..][0..head_copy_data], lv[dev_d_off..][0..head_copy_data]);
                } else {
                    @memcpy(lk[dev_d_off..][0..head_copy_data], sk[snp_d_off..][0..head_copy_data]);
                    @memcpy(lv[dev_d_off..][0..head_copy_data], sv[snp_d_off..][0..head_copy_data]);
                }
                if (is_q8) {
                    const dev_s_off = kv_sc_off + kh * max_ctx * 4;
                    const snp_s_off = n_kv_heads * head_snap_data + kh * head_snap_sc;
                    if (is_export) {
                        @memcpy(sk[snp_s_off..][0..head_copy_sc], lk[dev_s_off..][0..head_copy_sc]);
                        @memcpy(sv[snp_s_off..][0..head_copy_sc], lv[dev_s_off..][0..head_copy_sc]);
                    } else {
                        @memcpy(lk[dev_s_off..][0..head_copy_sc], sk[snp_s_off..][0..head_copy_sc]);
                        @memcpy(lv[dev_s_off..][0..head_copy_sc], sv[snp_s_off..][0..head_copy_sc]);
                    }
                }
            }
        }
    }

    fn runGlobalCopyParallel(
        self: *const Model,
        is_export: bool,
        snap_data: [*]u8,
        snap_pos: usize,
        copy_pos: usize,
        n_global: usize,
    ) void {
        const n_kv_heads = self.c.num_kv_heads;
        const hd = self.c.head_dim;
        const elem_bytes: usize = if (self.ergo_kv_q8) 1 else 2;
        const est_bytes = n_global * n_kv_heads * copy_pos * hd * elem_bytes * 2;
        const n_thr: usize = if (est_bytes >= 8 * 1024 * 1024 and n_global >= 4) @min(@as(usize, 16), n_global) else 1;
        if (n_thr == 1) {
            copyGlobalLayersWorker(is_export, self.ergo_kv_q8, self.k_cache_buf.ptr, self.v_cache_buf.ptr, self.kv_layer_stride, self.ergo_kv_sc_off, self.max_context, n_kv_heads, hd, snap_data, snap_pos, copy_pos, n_global, 0, n_global);
            return;
        }
        var threads: [16]?std.Thread = @splat(null);
        const per = (n_global + n_thr - 1) / n_thr;
        for (0..n_thr) |ti| {
            const s = ti * per;
            if (s >= n_global) break;
            const e = @min(s + per, n_global);
            threads[ti] = std.Thread.spawn(.{}, copyGlobalLayersWorker, .{
                is_export, self.ergo_kv_q8, self.k_cache_buf.ptr, self.v_cache_buf.ptr,
                self.kv_layer_stride, self.ergo_kv_sc_off, @as(usize, self.max_context),
                n_kv_heads, hd, snap_data, snap_pos, copy_pos, n_global, s, e,
            }) catch null;
            if (threads[ti] == null) {
                copyGlobalLayersWorker(is_export, self.ergo_kv_q8, self.k_cache_buf.ptr, self.v_cache_buf.ptr, self.kv_layer_stride, self.ergo_kv_sc_off, self.max_context, n_kv_heads, hd, snap_data, snap_pos, copy_pos, n_global, s, e);
            }
        }
        for (threads) |th| if (th) |t| t.join();
    }

    pub fn estimateErgoKvSnapshotBytes(self: *const Model) usize {
        if (self.c.arch != .ergo or self.pos == 0) return 0;
        const pos = self.pos;
        const n_global = self.c.numErgoGlobalLayers();
        const n_local = self.c.numErgoLocalLayers();
        const n_kv_heads = self.c.num_kv_heads;
        const hd = self.c.head_dim;
        const row_bytes: usize = self.c.kvProjOut() * 2;
        const w_keep: u32 = @intCast(self.c.local_attention_window + 256);
        const local_len: u32 = @min(pos, @min(w_keep, self.ergo_local_ring_size));
        const elem_bytes: usize = if (self.ergo_kv_q8) 1 else 2;
        const g_layer_bytes: usize = n_kv_heads * (@as(usize, pos) * hd * elem_bytes + (if (self.ergo_kv_q8) @as(usize, pos) * 4 else 0));
        const l_layer_bytes: usize = @as(usize, local_len) * row_bytes;
        return (n_global * g_layer_bytes + n_local * l_layer_bytes) * 2;
    }

    pub fn exportErgoKvSnapshot(self: *const Model, alloc: std.mem.Allocator) !ErgoModelSnapshot {
        if (self.c.arch != .ergo or self.pos == 0) return error.InvalidSnapshotState;
        const pos = self.pos;
        const n_global = self.c.numErgoGlobalLayers();
        const n_local = self.c.numErgoLocalLayers();
        const n_kv_heads = self.c.num_kv_heads;
        const hd = self.c.head_dim;
        const row_bytes: usize = self.c.kvProjOut() * 2;
        const w_keep: u32 = @intCast(self.c.local_attention_window + 256);
        const local_len: u32 = @min(pos, @min(w_keep, self.ergo_local_ring_size));
        const local_start: u32 = pos - local_len;

        const elem_bytes: usize = if (self.ergo_kv_q8) 1 else 2;
        const g_layer_bytes: usize = n_kv_heads * (@as(usize, pos) * hd * elem_bytes + (if (self.ergo_kv_q8) @as(usize, pos) * 4 else 0));
        const l_layer_bytes: usize = @as(usize, local_len) * row_bytes;
        const total_bytes: usize = (n_global * g_layer_bytes + n_local * l_layer_bytes) * 2;
        const data = try alloc.alloc(u8, total_bytes);
        errdefer alloc.free(data);

        self.runGlobalCopyParallel(true, data.ptr, pos, pos, n_global);

        var off: usize = n_global * g_layer_bytes * 2;
        const ring = self.ergo_local_ring_size;
        const slot0: usize = local_start % ring;
        const first_n: usize = @min(@as(usize, local_len), @as(usize, ring) - slot0);
        const second_n: usize = @as(usize, local_len) - first_n;
        for (0..n_local) |li| {
            const src_k = self.ergo_local_k_buf.ptr + li * self.ergo_local_kv_stride;
            @memcpy(data[off..][0 .. first_n * row_bytes], (src_k + slot0 * row_bytes)[0 .. first_n * row_bytes]);
            if (second_n > 0) {
                @memcpy(data[off + first_n * row_bytes ..][0 .. second_n * row_bytes], src_k[0 .. second_n * row_bytes]);
            }
            off += l_layer_bytes;
        }
        for (0..n_local) |li| {
            const src_v = self.ergo_local_v_buf.ptr + li * self.ergo_local_kv_stride;
            @memcpy(data[off..][0 .. first_n * row_bytes], (src_v + slot0 * row_bytes)[0 .. first_n * row_bytes]);
            if (second_n > 0) {
                @memcpy(data[off + first_n * row_bytes ..][0 .. second_n * row_bytes], src_v[0 .. second_n * row_bytes]);
            }
            off += l_layer_bytes;
        }
        return .{
            .pos = pos,
            .local_start = local_start,
            .local_len = local_len,
            .n_global = n_global,
            .n_local = n_local,
            .n_kv_heads = n_kv_heads,
            .head_dim = hd,
            .row_bytes = row_bytes,
            .is_q8 = self.ergo_kv_q8,
            .h128_mode = self.ergo_kv_h128,
            .data = data,
        };
    }

    pub fn canRestoreErgoSnapshot(self: *const Model, snap: *const ErgoModelSnapshot, target_pos: u32) bool {
        if (self.c.arch != .ergo or target_pos == 0 or target_pos > snap.pos or target_pos > self.max_context) return false;
        if (snap.is_q8 != self.ergo_kv_q8 or snap.h128_mode != self.ergo_kv_h128) return false;
        const w_local: u32 = @intCast(self.c.local_attention_window);
        return (target_pos -| w_local) >= snap.local_start;
    }

    pub fn restoreErgoKvSnapshot(self: *Model, snap: *const ErgoModelSnapshot, target_pos: u32) bool {
        if (!self.canRestoreErgoSnapshot(snap, target_pos)) return false;
        const row_bytes = snap.row_bytes;
        const elem_bytes: usize = if (snap.is_q8) 1 else 2;
        const g_layer_snap: usize = snap.n_kv_heads * (@as(usize, snap.pos) * snap.head_dim * elem_bytes + (if (snap.is_q8) @as(usize, snap.pos) * 4 else 0));
        const l_snap_bytes: usize = @as(usize, snap.local_len) * row_bytes;
        const l_copy_len: usize = @as(usize, target_pos - snap.local_start);

        self.runGlobalCopyParallel(false, snap.data.ptr, snap.pos, target_pos, snap.n_global);

        var off: usize = snap.n_global * g_layer_snap * 2;
        const ring = self.ergo_local_ring_size;
        const slot0: usize = snap.local_start % ring;
        const first_n: usize = @min(l_copy_len, @as(usize, ring) - slot0);
        const second_n: usize = l_copy_len - first_n;
        for (0..snap.n_local) |li| {
            const dst_k = self.ergo_local_k_buf.ptr + li * self.ergo_local_kv_stride;
            @memcpy((dst_k + slot0 * row_bytes)[0 .. first_n * row_bytes], snap.data[off..][0 .. first_n * row_bytes]);
            if (second_n > 0) {
                @memcpy(dst_k[0 .. second_n * row_bytes], snap.data[off + first_n * row_bytes ..][0 .. second_n * row_bytes]);
            }
            off += l_snap_bytes;
        }
        for (0..snap.n_local) |li| {
            const dst_v = self.ergo_local_v_buf.ptr + li * self.ergo_local_kv_stride;
            @memcpy((dst_v + slot0 * row_bytes)[0 .. first_n * row_bytes], snap.data[off..][0 .. first_n * row_bytes]);
            if (second_n > 0) {
                @memcpy(dst_v[0 .. second_n * row_bytes], snap.data[off + first_n * row_bytes ..][0 .. second_n * row_bytes]);
            }
            off += l_snap_bytes;
        }
        self.pos = target_pos;
        self.ergo_local_hwm = target_pos;
        return true;
    }

    /// Prefill prompt tokens in chunks up to `chunk_size` (<= max_rows).
    /// Returns the greedy next token ID predicted from the final prompt position (and populates `logits_buf`).
    pub fn prefill(self: *Model, prompt: []const u32, chunk_size: u32) !u32 {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
        const eff_chunk: u32 = if (self.c.arch == .ergo and chunk_size < self.max_rows) self.max_rows else chunk_size;
        const cap = @min(eff_chunk, self.max_rows);
        var offset: usize = 0;
        var next_tok: u32 = 0;
        while (offset < prompt.len) {
            const n: u32 = @intCast(@min(prompt.len - offset, cap));
            const is_last = (offset + n == prompt.len);
            next_tok = try self.forwardCommitChain(prompt[offset..][0..n], is_last, is_last);
            offset += n;
        }
        return next_tok;
    }

    /// Multimodal VLM prefill: replaces each occurrence of `image_token_id` in `prompt` with the next
    /// BF16 vision embedding row from `vis_embs [total_vis_tokens * hidden_size]` after text embed scaling.
    pub fn prefillWithEmbeddings(
        self: *Model,
        prompt: []const u32,
        vis_embs: []const u16,
        image_token_id: u32,
        chunk_size: u32,
    ) !u32 {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
        if (vis_embs.len == 0) return self.prefill(prompt, chunk_size);
        const total_vis: usize = vis_embs.len / self.c.hidden_size;

        const vis_buf = try self.ctx.allocBuffer(vis_embs.len * 2);
        defer self.ctx.freeBuffer(vis_buf);
        @memcpy(vis_buf.slice(u16, vis_embs.len), vis_embs);
        self.ctx.commitResidency();

        const cap = @min(chunk_size, self.max_rows);
        const safe_toks = try self.a.alloc(u32, cap);
        defer self.a.free(safe_toks);

        self.splice_embs_ref = vis_buf.view(0);
        defer self.splice_embs_ref = null;

        var offset: usize = 0;
        var vis_cursor: usize = 0;
        var next_tok: u32 = 0;
        while (offset < prompt.len) {
            const n: u32 = @intCast(@min(prompt.len - offset, cap));
            const is_last = (offset + n == prompt.len);
            const sidx = self.splice_idx_buf.slice(i32, n);
            var has_any_vis = false;
            for (0..n) |r| {
                const tid = prompt[offset + r];
                if (tid == image_token_id and vis_cursor < total_vis) {
                    sidx[r] = @intCast(vis_cursor);
                    safe_toks[r] = 0; // safe in-bounds dummy for embed_lookup; overwritten by splice_vision_embs
                    vis_cursor += 1;
                    has_any_vis = true;
                } else {
                    sidx[r] = -1;
                    safe_toks[r] = tid;
                }
            }
            self.splice_embs_ref = if (has_any_vis) vis_buf.view(0) else null;
            next_tok = try self.forwardCommitChain(safe_toks[0..n], is_last, is_last);
            offset += n;
        }
        return next_tok;
    }

    /// Decode one token (committed immediately) using fused LM-head argmax (zero logits_buf write).
    pub fn step(self: *Model, token: u32) !u32 {
        const one = [1]u32{token};
        return self.forwardCommitChain(&one, true, false);
    }

    /// Decode one token (committed immediately) and materialize full bf16 logits in `logits_buf` (for sampling).
    pub fn stepWithLogits(self: *Model, token: u32) !u32 {
        const one = [1]u32{token};
        return self.forwardCommitChain(&one, true, true);
    }

    /// Speculatively verify a linear chain `tokens[0..rows]` without committing GDN state or `pos`.
    /// Returns the slice of target greedy picks `picks[0..rows]` (in shared memory, valid until next call).
    pub fn verifyChain(self: *Model, tokens: []const u32) ![]const u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_rows) return error.BatchTooLarge;
        const rows: u32 = @intCast(tokens.len);
        var parents: [128]i32 = undefined;
        for (0..rows) |r| parents[r] = @as(i32, @intCast(r)) - 1;
        return self.verifyTree(tokens, parents[0..rows], false);
    }

    /// Speculatively verify an arbitrary tree (`parents[0] == -1`, `parents[r] < r`) without committing GDN state or `pos`.
    /// Returns greedy picks `picks[0..rows]`. Call `commitKeep` afterwards with the accepted row indices!
    pub fn verifyTree(self: *Model, tokens: []const u32, parents: []const i32, is_tree: bool) ![]const u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_rows or parents.len != tokens.len) return error.BatchTooLarge;
        const rows: u32 = @intCast(tokens.len);
        if (@as(usize, self.pos) + rows > self.max_context) return error.ContextLengthExceeded;

        const t_start = nowMs();

        const tok_dst = self.tokens_buf.slice(u32, rows);
        const pos_dst = self.positions_buf.slice(u32, rows);
        const slot_dst = self.kv_slots_buf.slice(u32, rows);
        const seq_dst = self.seq_lens_buf.slice(u32, rows);
        const mask_dst = self.tree_masks_buf.slice([4]u32, rows);
        const win_dst = self.conv_windows_buf.slice([4]u32, rows);
        const step_dst = self.scan_steps_buf.slice(u32, rows);

        // Compute depth, positions, KV slots, 128-bit ancestor masks, and 4-tap conv windows
        var depths: [128]u32 = undefined;
        for (0..rows) |r| {
            const p = parents[r];
            depths[r] = if (p < 0) 0 else depths[@intCast(p)] + 1;
            tok_dst[r] = tokens[r];
            pos_dst[r] = self.pos + depths[r];
            slot_dst[r] = self.pos + @as(u32, @intCast(r));
            seq_dst[r] = self.pos + @as(u32, @intCast(r)) + 1;

            // Ancestor mask for FlashAttention
            var mask: [4]u32 = .{ 0, 0, 0, 0 };
            var cur: i32 = @intCast(r);
            while (cur >= 0) {
                const uc: u32 = @intCast(cur);
                mask[uc >> 5] |= (@as(u32, 1) << @intCast(uc & 31));
                cur = parents[uc];
            }
            mask_dst[r] = mask;

            // 4-tap causal conv window walking 3 steps back along tree parents
            var w: [4]u32 = undefined;
            var node: i32 = @intCast(r);
            var back_from_root: u32 = 0;
            var tap_i: usize = 4;
            while (tap_i > 0) {
                tap_i -= 1;
                if (node >= 0) {
                    w[tap_i] = 3 + @as(u32, @intCast(node));
                    node = parents[@intCast(node)];
                } else {
                    // 1 step before root -> history[2], 2 steps -> history[1], 3 steps -> history[0]
                    w[tap_i] = if (back_from_root < 3) 2 - back_from_root else 0;
                    back_from_root += 1;
                }
            }
            win_dst[r] = w;
        }

        const slots_needed = if (is_tree) compileTreeSteps(parents, step_dst) else blk: {
            for (0..rows) |r| step_dst[r] = @intCast(r);
            break :blk @as(u32, 0);
        };

        try self.executeForward(rows, true, false, true, true, is_tree, slots_needed, t_start);
        return self.out_tok_buf.slice(u32, rows);
    }

    /// Commit the accepted path `accepted_rows[0..keep_len]` after `verifyChain` or `verifyTree`.
    /// Updates all linear layers' GDN state + conv history, compacts KV cache if non-contiguous, and advances `pos`.
    pub fn commitKeep(self: *Model, accepted_rows: []const u32) !void {
        const keep_len: u32 = @intCast(accepted_rows.len);
        std.debug.assert(keep_len > 0 and keep_len <= self.max_rows);

        var contiguous = true;
        const step_dst = self.scan_steps_buf.slice(u32, keep_len);
        const keep_dst = self.keep_rows_buf.slice(u32, keep_len);
        for (accepted_rows, 0..) |r, i| {
            step_dst[i] = r;
            keep_dst[i] = r;
            if (r != i) contiguous = false;
        }

        // Compute new 3-tap history sources from [hist0, hist1, hist2, keep_qkv[accepted_rows...]]
        const hist_src0: u32 = if (keep_len >= 3) 3 + accepted_rows[keep_len - 3] else if (keep_len == 2) 2 else 1;
        const hist_src1: u32 = if (keep_len >= 2) 3 + accepted_rows[keep_len - 2] else 2;
        const hist_src2: u32 = 3 + accepted_rows[keep_len - 1];

        const c = self.c;
        const n_lin = c.numLinearLayers();
        if (n_lin == 0 and contiguous) {
            self.pos += keep_len;
            return;
        }
        if (c.arch == .ergo) {
            // Fast 15-us host-side compaction across 16 global + 48 local SWA ring layers (GPU is idle after verifyTree!)
            const row_bytes: usize = c.kvProjOut() * 2;
            var tmp_k: [32 * 2048]u8 = undefined;
            var tmp_v: [32 * 2048]u8 = undefined;
            std.debug.assert(keep_len <= 32 and row_bytes <= 2048);
            const n_global = c.numErgoGlobalLayers();
            const n_kvh = c.num_kv_heads;
            const hd_b: usize = c.head_dim * (if (self.ergo_kv_q8) @as(usize, 1) else @as(usize, 2));
            var tmp_sc_k: [32]f32 = undefined;
            var tmp_sc_v: [32]f32 = undefined;
            for (0..n_global) |gi| {
                const kp = self.k_cache_buf.ptr + gi * self.kv_layer_stride;
                const vp = self.v_cache_buf.ptr + gi * self.kv_layer_stride;
                for (0..n_kvh) |kh| {
                    const h_off = kh * @as(usize, self.max_context) * hd_b;
                    for (accepted_rows, 0..) |r, i| {
                        const src_off = h_off + @as(usize, self.pos + r) * hd_b;
                        @memcpy(tmp_k[i * hd_b ..][0..hd_b], kp[src_off..][0..hd_b]);
                        @memcpy(tmp_v[i * hd_b ..][0..hd_b], vp[src_off..][0..hd_b]);
                    }
                    const dst_off = h_off + @as(usize, self.pos) * hd_b;
                    @memcpy(kp[dst_off..][0 .. keep_len * hd_b], tmp_k[0 .. keep_len * hd_b]);
                    @memcpy(vp[dst_off..][0 .. keep_len * hd_b], tmp_v[0 .. keep_len * hd_b]);
                    if (self.ergo_kv_q8) {
                        const sk_base: [*]f32 = @ptrCast(@alignCast(kp + self.ergo_kv_sc_off + kh * @as(usize, self.max_context) * 4));
                        const sv_base: [*]f32 = @ptrCast(@alignCast(vp + self.ergo_kv_sc_off + kh * @as(usize, self.max_context) * 4));
                        for (accepted_rows, 0..) |r, i| {
                            tmp_sc_k[i] = sk_base[self.pos + r];
                            tmp_sc_v[i] = sv_base[self.pos + r];
                        }
                        for (0..keep_len) |i| {
                            sk_base[self.pos + i] = tmp_sc_k[i];
                            sv_base[self.pos + i] = tmp_sc_v[i];
                        }
                    }
                }
            }
            const n_local = c.numErgoLocalLayers();
            const ring = self.ergo_local_ring_size;
            for (0..n_local) |li| {
                const kp = self.ergo_local_k_buf.ptr + li * self.ergo_local_kv_stride;
                const vp = self.ergo_local_v_buf.ptr + li * self.ergo_local_kv_stride;
                for (accepted_rows, 0..) |r, i| {
                    const src_slot: usize = (self.pos + r) % ring;
                    @memcpy(tmp_k[i * row_bytes ..][0..row_bytes], kp[src_slot * row_bytes ..][0..row_bytes]);
                    @memcpy(tmp_v[i * row_bytes ..][0..row_bytes], vp[src_slot * row_bytes ..][0..row_bytes]);
                }
                for (0..keep_len) |i| {
                    const dst_slot: usize = (self.pos + @as(u32, @intCast(i))) % ring;
                    @memcpy(kp[dst_slot * row_bytes ..][0..row_bytes], tmp_k[i * row_bytes ..][0..row_bytes]);
                    @memcpy(vp[dst_slot * row_bytes ..][0..row_bytes], tmp_v[i * row_bytes ..][0..row_bytes]);
                }
            }
            self.pos += keep_len;
            self.ergo_local_hwm = @max(self.ergo_local_hwm, self.pos);
            return;
        }
        const gdn_qkv_dim: u32 = @intCast(c.gdnQkvDim());

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // Advance all GDN layers (state + conv history) in one pass
        for (0..n_lin) |lin_idx| {
            const state_ref = self.gdn_state_buf.view(lin_idx * self.gdn_state_stride);
            const hist_ref = self.gdn_hist_buf.view(lin_idx * self.gdn_hist_stride);
            const vbase = lin_idx * self.gdn_vl.layer_stride;

            enc.setPipeline(self.p.gdn_scan_1.?);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.q_off), 0);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.k_off), 1);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.v_off), 2);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.decay_off), 3);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.mix_off), 4);
            enc.setRef(state_ref, 5);
            enc.setBuffer(self.scan_steps_buf, 0, 6);
            enc.setValue(GdnScanParams{
                .rows = keep_len,
                .nk = @intCast(c.gdn_k_heads),
                .nv = @intCast(c.gdn_v_heads),
                .commit_state = 1,
            }, 7);
            enc.setBuffer(self.gdn_scan_out_buf, 0, 8);
            enc.dispatchGroups(.{ .width = 1, .height = c.gdn_v_dim / 4, .depth = c.gdn_v_heads }, .{ .width = 32, .height = 1, .depth = 1 });

            enc.setPipeline(self.p.gdn_commit_history.?);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.qkv_off), 0);
            enc.setRef(hist_ref, 1);
            enc.setValue(GdnHistCommitParams{
                .qkv_dim = gdn_qkv_dim,
                .in_proj_stride = gdn_qkv_dim,
                .src0 = hist_src0,
                .src1 = hist_src1,
                .src2 = hist_src2,
            }, 2);
            enc.dispatchThreads(.{ .width = gdn_qkv_dim / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }

        // If tree accepted rows were non-contiguous, compact K/V cache slots into [pos .. pos + keep_len)
        if (!contiguous) {
            const n_full = c.numFullLayers();
            const row_u4: u32 = @intCast((c.num_kv_heads * c.head_dim * 2) / 16);
            const kp = KvCompactParams{
                .base_pos = self.pos,
                .keep_len = keep_len,
                .row_u4 = row_u4,
            };
            for (0..n_full) |full_idx| {
                const k_ref = self.k_cache_buf.view(full_idx * self.kv_layer_stride);
                const v_ref = self.v_cache_buf.view(full_idx * self.kv_layer_stride);

                enc.setPipeline(self.p.kv_compact_gather);
                enc.setRef(k_ref, 0);
                enc.setRef(v_ref, 1);
                enc.setBuffer(self.keep_rows_buf, 0, 2);
                enc.setBuffer(self.kv_tmp_k_buf, 0, 3);
                enc.setBuffer(self.kv_tmp_v_buf, 0, 4);
                enc.setValue(kp, 5);
                enc.dispatchThreads(.{ .width = row_u4, .height = keep_len, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.kv_compact_scatter);
                enc.setBuffer(self.kv_tmp_k_buf, 0, 0);
                enc.setBuffer(self.kv_tmp_v_buf, 0, 1);
                enc.setRef(k_ref, 2);
                enc.setRef(v_ref, 3);
                enc.setValue(kp, 4);
                enc.dispatchThreads(.{ .width = row_u4, .height = keep_len, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();
        self.pos += keep_len;
    }

    pub fn resetErgoDiag(self: *Model) void {
        self.diag_l0_tot = 0; self.diag_l0_zero = 0; self.diag_l0_g4z = 0; self.diag_l0_g32z = 0;
        self.diag_sh_tot = 0; self.diag_sh_zero = 0; self.diag_sh_g4z = 0; self.diag_sh_g16z = 0; self.diag_sh_g32z = 0; self.diag_sh_steps = 0;
        self.diag_moe_layers = 0; self.diag_moe_distinct = 0; self.diag_moe_bins = @splat(0); self.diag_moe_maxc = 0;
        self.diag_moe_tasks_256 = 0; self.diag_moe_tasks_192 = 0; self.diag_moe_tasks_160 = 0; self.diag_moe_tasks_129 = 0; self.diag_moe_tasks_128 = 0;
        self.diag_moe_heavy_256 = 0; self.diag_moe_heavy_129 = 0;
    }

    fn recordErgoDiag(self: *Model, cur_rows: u32, is_moe: bool) void {
        if (cur_rows == 1) {
            const len: usize = if (is_moe) self.c.moe_shared_intermediate_size else self.c.first_dense_intermediate_size;
            const buf = self.proj_big_buf.slice(u16, len);
            var z: u64 = 0;
            var g4z: u64 = 0;
            var g16z: u64 = 0;
            var g32z: u64 = 0;
            var i: usize = 0;
            while (i < len) : (i += 32) {
                var all32 = true;
                var j16: usize = 0;
                while (j16 < 32) : (j16 += 16) {
                    var all16 = true;
                    var j4: usize = 0;
                    while (j4 < 16) : (j4 += 4) {
                        var all4 = true;
                        for (0..4) |k| {
                            if ((buf[i + j16 + j4 + k] & 0x7FFF) == 0) {
                                z += 1;
                            } else {
                                all4 = false;
                                all16 = false;
                                all32 = false;
                            }
                        }
                        if (all4) g4z += 1;
                    }
                    if (all16) g16z += 1;
                }
                if (all32) g32z += 1;
            }
            if (!is_moe) {
                self.diag_l0_tot += len; self.diag_l0_zero += z; self.diag_l0_g4z += g4z; self.diag_l0_g32z += g32z;
            } else {
                self.diag_sh_tot += len; self.diag_sh_zero += z; self.diag_sh_g4z += g4z; self.diag_sh_g16z += g16z; self.diag_sh_g32z += g32z; self.diag_sh_steps += 1;
            }
        }
        if (is_moe) {
            const total_slots: usize = @as(usize, cur_rows) * self.c.num_experts_per_tok;
            const inds = self.moe_inds_buf.slice(u32, total_slots);
            var cnt: [256]u32 = @splat(0);
            for (inds) |e| {
                if (e < 256) cnt[e] += 1;
            }
            self.diag_moe_layers += 1;
            for (cnt) |c0| {
                if (c0 > self.diag_moe_maxc) self.diag_moe_maxc = c0;
                if (c0 > 0) self.diag_moe_distinct += 1;
                const b: usize = if (c0 == 0) 0 else if (c0 <= 16) 1 else if (c0 <= 32) 2 else if (c0 <= 64) 3 else if (c0 <= 96) 4 else if (c0 <= 128) 5 else if (c0 <= 192) 6 else if (c0 <= 255) 7 else if (c0 <= 512) 8 else 9;
                self.diag_moe_bins[b] += 1;
                if (c0 > 0) {
                    const q = c0 >> 8;
                    const r = c0 & 255;
                    inline for (.{ .{ 256, &self.diag_moe_tasks_256 }, .{ 192, &self.diag_moe_tasks_192 }, .{ 160, &self.diag_moe_tasks_160 }, .{ 129, &self.diag_moe_tasks_129 } }) |cfg| {
                        const hm: u32 = cfg[0];
                        const take: u32 = if (r >= hm) 1 else 0;
                        const nh = q + take;
                        const rem_l = if (take != 0) 0 else r;
                        const nl = (rem_l + 127) >> 7;
                        cfg[1].* += nh + nl;
                        if (hm == 256) self.diag_moe_heavy_256 += nh;
                        if (hm == 129) self.diag_moe_heavy_129 += nh;
                    }
                    self.diag_moe_tasks_128 += (c0 + 127) >> 7;
                }
            }
        }
    }

    pub fn readLogit(self: *const Model, token_id: usize) f32 {
        const raw = self.logits_buf.slice(u16, self.c.vocab_size)[token_id];
        return @bitCast(@as(u32, raw) << 16);
    }

    /// Sample one token from row `row` of `logits_buf` using `params` (greedy fast-path when temp == 0).
    pub fn sampleRow(self: *const Model, row: usize, params: samp_mod.SamplingParams, rng: *samp_mod.Rng) !u32 {
        return self.sampleRowWithPenalties(row, params, rng, null);
    }

    pub fn sampleRowWithPenalties(
        self: *const Model,
        row: usize,
        params: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
        seen_counts: ?*const std.AutoHashMap(u32, u32),
    ) !u32 {
        const greedy = self.out_tok_buf.slice(u32, row + 1)[row];
        const has_pen = seen_counts != null and
            ((params.repetition_penalty != 1.0 and params.repetition_penalty > 0.0) or
                params.frequency_penalty != 0.0 or params.presence_penalty != 0.0);
        if (params.temperature <= 1e-6 and !has_pen) return greedy;
        const max_v = self.out_val_buf.slice(f32, row + 1)[row];
        const all_logits = self.logits_buf.slice(u16, (row + 1) * self.c.vocab_size);
        const row_logits = all_logits[row * self.c.vocab_size ..][0..self.c.vocab_size];
        return samp_mod.sampleLogitsWithPenalties(self.a, row_logits, greedy, max_v, params, rng, seen_counts);
    }

    /// Public projection helper reused by multi-stream batching.
    pub fn dispatchQkPub(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: LinearWeight, sums: BufferRef, y: BufferRef, rows: u32, parts: u32) void {
        self.dispatchQk(enc, x, w, sums, y, rows, parts);
    }

    /// Universal token embedding dispatch (fast 4-bit g64 path or general 2-8b/BF16/F16/F32 path).
    pub fn dispatchEmbed(self: *const Model, enc: *mtl.Encoder, tokens: BufferRef, out: BufferRef, rows: u32) void {
        if (self.w.embed.isFastQk4()) {
            enc.setPipeline(self.p.embed_lookup);
            enc.setRef(tokens, 0);
            enc.setRef(self.w.embed.codes, 1);
            enc.setRef(self.w.embed.scales, 2);
            enc.setRef(self.w.embed.biases, 3);
            enc.setRef(out, 4);
            enc.setValue(EmbedParams{ .rows = rows, .hidden = @intCast(self.c.hidden_size) }, 5);
            enc.dispatchThreads(.{ .width = self.c.hidden_size / 8, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        enc.setPipeline(self.p.embed_lookup_any);
        enc.setRef(tokens, 0);
        enc.setRef(self.w.embed.codes, 1);
        enc.setRef(self.w.embed.scales, 2);
        enc.setRef(self.w.embed.biases, 3);
        enc.setRef(out, 4);
        enc.setValue(AffineParams{
            .rows = rows,
            .N = @intCast(self.c.vocab_size),
            .K = @intCast(self.c.hidden_size),
            .ldx = @intCast(self.c.hidden_size),
            .ldo = @intCast(self.c.hidden_size),
            .bits = self.w.embed.bits,
            .gs = self.w.embed.gs,
            .sb_dtype = @backingInt(self.w.embed.sb_dtype),
            .add_res = 0,
        }, 5);
        enc.dispatchGroups(.{ .width = (self.c.hidden_size + 31) / 32, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    }

    /// Return a host-readable bf16 slice for captured tap `tap_idx` (0..4) at row `row`.
    pub fn tapRowBf16(self: *const Model, tap_idx: usize, row: usize) []const u16 {
        const tb = self.taps_buf orelse unreachable;
        const off = tap_idx * self.taps_layer_stride + row * self.c.hidden_size * 2;
        const ptr: [*]const u16 = @ptrCast(@alignCast(tb.ptr + off));
        return ptr[0..self.c.hidden_size];
    }

    fn dispatchQk(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: LinearWeight, sums: BufferRef, y: BufferRef, rows: u32, parts: u32) void {
        self.dispatchQkOpt(enc, x, w, sums, y, rows, parts, false);
    }

    fn dispatchAffine(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: AffineMatrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
        const params = AffineParams{
            .rows = rows,
            .N = m.n,
            .K = m.k,
            .ldx = ldx,
            .ldo = ldo,
            .bits = m.bits,
            .gs = m.gs,
            .sb_dtype = @backingInt(m.sb_dtype),
            .add_res = if (add_residual) 1 else 0,
        };
        if (rows == 1) {
            enc.setPipeline(self.p.qmv_affine_any);
            enc.setRef(x, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(m.biases, 3);
            enc.setRef(y, 4);
            enc.setValue(params, 5);
            enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(self.p.qmm_affine_any);
            enc.setRef(x, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(m.biases, 3);
            enc.setRef(y, 4);
            enc.setValue(params, 5);
            enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
    }

    pub fn wantQ8PrefillI8(self: *const Model, rows: u32, m: Q8Matrix) bool {
        const ep = self.p.ergo orelse return false;
        const q8_i8_en: u32 = if (std.c.getenv("ERGO_Q8_PREFILL_INT8")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch 1) else 1;
        if (q8_i8_en == 0 or std.c.getenv("ERGO_NO_PREFILL_INT8") != null) return false;
        if (m.per_row) {
            if (rows < 64 or (m.k & 15) != 0) return false;
            if (ep.q8_nax_i8_perrow_128x128_bf16 == null or ep.q8_nax_i8_perrow_64x64_bf16 == null) return false;
            const x_sc_off: usize = (@as(usize, rows) * m.k + 255) & ~@as(usize, 255);
            const need_bytes: usize = x_sc_off + @as(usize, rows) * 4;
            return self.ergo_moe_xrot_buf.len >= @max(need_bytes, (@as(usize, rows) + 128) * m.k);
        }
        const q8_i8_min: u32 = if (std.c.getenv("ERGO_Q8_I8_MIN")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch 512) else 512;
        if (rows < q8_i8_min or (m.k & 127) != 0 or m.n < 512) return false;
        if (ep.q8_quantize_x_g128 == null or ep.q8_nax_i8_128_bf16 == null or ep.q8_nax_i8_128_relu2 == null) return false;
        const x_sc_off: usize = (@as(usize, rows) * m.k + 255) & ~@as(usize, 255);
        const need_bytes: usize = x_sc_off + @as(usize, rows) * (m.k >> 7) * 4;
        return self.ergo_moe_xrot_buf.len >= @max(need_bytes, (@as(usize, rows) + 256) * m.k);
    }

    pub fn dispatchQ8PreQuant(self: *const Model, enc: *mtl.Encoder, m: Q8Matrix, y: BufferRef, rows: u32, add_residual: bool, fuse_relu2: bool) void {
        const ep = self.p.ergo.?;
        const params = ErgoQ8Params{
            .rows = rows,
            .n = m.n,
            .k = m.k,
            .add_res = if (add_residual) 1 else 0,
        };
        const x_sc_off: usize = (@as(usize, rows) * m.k + 255) & ~@as(usize, 255);
        if (m.per_row) {
            const use_128 = (rows >= 256) and (m.n >= 256);
            const kp = if (use_128)
                (if (fuse_relu2) ep.q8_nax_i8_perrow_128x128_relu2.? else ep.q8_nax_i8_perrow_128x128_bf16.?)
            else
                (if (fuse_relu2) ep.q8_nax_i8_perrow_64x64_relu2.? else ep.q8_nax_i8_perrow_64x64_bf16.?);
            enc.setPipeline(kp);
            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 0);
            enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 1);
            enc.setRef(m.codes, 2);
            enc.setRef(m.scales, 3);
            enc.setRef(y, 4);
            enc.setValue(params, 5);
            if (use_128) {
                enc.dispatchGroups(.{ .width = (rows + 127) / 128, .height = (m.n + 127) / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                enc.dispatchGroups(.{ .width = (rows + 63) / 64, .height = (m.n + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            return;
        }
        const use_256 = (rows >= 1024) and (std.c.getenv("ERGO_Q8_I8_4SG") == null) and ep.q8_nax_i8_256_bf16 != null and ep.q8_nax_i8_256_relu2 != null;
        const ip = if (use_256)
            (if (fuse_relu2) ep.q8_nax_i8_256_relu2.? else ep.q8_nax_i8_256_bf16.?)
        else
            (if (fuse_relu2) ep.q8_nax_i8_128_relu2.? else ep.q8_nax_i8_128_bf16.?);
        enc.setPipeline(ip);
        enc.setBuffer(self.ergo_moe_xrot_buf, 0, 0);
        enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 1);
        enc.setRef(m.codes, 2);
        enc.setRef(m.scales, 3);
        enc.setRef(y, 4);
        enc.setValue(params, 5);
        if (use_256) {
            enc.dispatchGroups(.{ .width = (rows + 255) / 256, .height = (m.n + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = (rows + 127) / 128, .height = (m.n + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
    }

    pub fn dispatchQ8(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Q8Matrix, y: BufferRef, rows: u32, add_residual: bool, fuse_relu2: bool) void {
        const ep = self.p.ergo.?;
        const params = ErgoQ8Params{
            .rows = rows,
            .n = m.n,
            .k = m.k,
            .add_res = if (add_residual) 1 else 0,
        };
        if (m.per_row) {
            if (rows == 1) {
                var x_in = x;
                if (m.rht512) {
                    enc.setPipeline(ep.rht512_bf16);
                    enc.setRef(x, 0);
                    enc.setBuffer(self.ergo_rht_x_buf, 0, 1);
                    enc.setValue(params, 2);
                    enc.dispatchGroups(.{ .width = m.k / 512, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();
                    x_in = self.ergo_rht_x_buf.view(0);
                }
                enc.setPipeline(if (fuse_relu2) ep.q8_mv1_perrow_relu2 else ep.q8_mv1_perrow_bf16);
                enc.setRef(x_in, 0);
                enc.setRef(m.codes, 1);
                enc.setRef(m.scales, 2);
                enc.setRef(y, 3);
                enc.setValue(params, 4);
                enc.dispatchGroups(.{ .width = (m.n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                return;
            }
            const x_sc_off: usize = (@as(usize, rows) * m.k + 255) & ~@as(usize, 255);
            const need_b: usize = x_sc_off + @as(usize, rows) * 4;
            const q_pipe = if (m.rht512) ep.q8_quantize_x_row_rht512 else ep.q8_quantize_x_row;
            const can_i8_pr = (rows >= 64) and ((m.k & 15) == 0) and (std.c.getenv("ERGO_NO_PREFILL_INT8") == null) and (q_pipe != null) and
                (ep.q8_nax_i8_perrow_128x128_bf16 != null) and (ep.q8_nax_i8_perrow_64x64_bf16 != null) and
                (self.ergo_moe_xrot_buf.len >= @max(need_b, (@as(usize, rows) + 128) * m.k));
            if (can_i8_pr) {
                enc.setPipeline(q_pipe.?);
                enc.setRef(x, 0);
                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 1);
                enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 2);
                enc.setValue(params, 3);
                enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                enc.barrier();
                const use_128 = (rows >= 256) and (m.n >= 256);
                const kp = if (use_128)
                    (if (fuse_relu2) ep.q8_nax_i8_perrow_128x128_relu2.? else ep.q8_nax_i8_perrow_128x128_bf16.?)
                else
                    (if (fuse_relu2) ep.q8_nax_i8_perrow_64x64_relu2.? else ep.q8_nax_i8_perrow_64x64_bf16.?);
                enc.setPipeline(kp);
                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 0);
                enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 1);
                enc.setRef(m.codes, 2);
                enc.setRef(m.scales, 3);
                enc.setRef(y, 4);
                enc.setValue(params, 5);
                if (use_128) {
                    enc.dispatchGroups(.{ .width = (rows + 127) / 128, .height = (m.n + 127) / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                } else {
                    enc.dispatchGroups(.{ .width = (rows + 63) / 64, .height = (m.n + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                return;
            }
            // Small-batch (rows=2..63) or BF16-forced NAX16 per-row!
            var x_in = x;
            if (m.rht512) {
                const dst_buf = if (@as(usize, rows) * m.k * 2 <= self.ergo_rht_x_buf.len) self.ergo_rht_x_buf else self.ergo_moe_xrot_buf;
                enc.setPipeline(ep.rht512_bf16);
                enc.setRef(x, 0);
                enc.setBuffer(dst_buf, 0, 1);
                enc.setValue(params, 2);
                enc.dispatchGroups(.{ .width = m.k / 512, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();
                x_in = dst_buf.view(0);
            }
            enc.setPipeline(if (fuse_relu2) ep.q8_nax_16_perrow_relu2.? else ep.q8_nax_16_perrow_bf16.?);
            enc.setRef(x_in, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(y, 3);
            enc.setValue(params, 4);
            enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = (rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        if (rows == 1) {
            enc.setPipeline(if (fuse_relu2) ep.q8_mv1_relu2 else ep.q8_mv1_bf16);
            enc.setRef(x, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(y, 3);
            enc.setValue(params, 4);
            enc.dispatchGroups(.{ .width = (m.n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (rows <= 8) {
            // Use M5 NAX 16-row kernel for rows >= min_nax (default 2: faster than scalar MV on prose verify K=2..3 too!)
            const nax_min: u32 = if (std.c.getenv("ERGO_NAX_MIN_ROWS")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch 2) else 2;
            if (rows >= nax_min) {
                if (if (fuse_relu2) ep.q8_nax_16_relu2 else ep.q8_nax_16_bf16) |np| {
                    enc.setPipeline(np);
                    enc.setRef(x, 0);
                    enc.setRef(m.codes, 1);
                    enc.setRef(m.scales, 2);
                    enc.setRef(y, 3);
                    enc.setValue(params, 4);
                    enc.dispatchGroups(.{ .width = (m.n + 31) / 32, .height = (rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    return;
                }
            }
            enc.setPipeline(if (fuse_relu2) ep.q8_mv_relu2 else ep.q8_mv_bf16);
            enc.setRef(x, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(y, 3);
            enc.setValue(params, 4);
            enc.dispatchGroups(.{ .width = (m.n + 15) / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            if (self.wantQ8PrefillI8(rows, m)) {
                const qp = ep.q8_quantize_x_g128.?;
                const x_sc_off: usize = (@as(usize, rows) * m.k + 255) & ~@as(usize, 255);
                enc.setPipeline(qp);
                enc.setRef(x, 0);
                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 1);
                enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 2);
                enc.setValue(params, 3);
                enc.dispatchGroups(.{ .width = (m.k + 8191) / 8192, .height = rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                enc.barrier();
                self.dispatchQ8PreQuant(enc, m, y, rows, add_residual, fuse_relu2);
                return;
            }
            const q8_wide_mode: u32 = if (std.c.getenv("ERGO_Q8_WIDE")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch 1) else 1;
            if (rows >= 65 and q8_wide_mode > 0 and (m.k & 127) == 0) {
                const use_256 = (q8_wide_mode >= 2) and (rows >= 256) and (m.n >= 4096);
                const use_deq64 = !use_256 and (rows <= 256);
                const wide_r: u32 = if (use_256) 256 else if (use_deq64) 64 else 128;
                const wide_thr: u32 = if (use_256) 256 else 128;
                const wide_p: ?Pipeline = if (use_256)
                    (if (fuse_relu2) ep.q8_nax_256_relu2 else ep.q8_nax_256_bf16)
                else if (use_deq64)
                    (if (fuse_relu2) ep.q8_nax_deq64_relu2 else ep.q8_nax_deq64_bf16)
                else
                    (if (fuse_relu2) ep.q8_nax_128_relu2 else ep.q8_nax_128_bf16);
                if (wide_p) |wp| {
                    enc.setPipeline(wp);
                    enc.setRef(x, 0);
                    enc.setRef(m.codes, 1);
                    enc.setRef(m.scales, 2);
                    enc.setRef(y, 3);
                    enc.setValue(params, 4);
                    enc.dispatchGroups(.{ .width = (rows + wide_r - 1) / wide_r, .height = (m.n + 63) / 64, .depth = 1 }, .{ .width = wide_thr, .height = 1, .depth = 1 });
                    return;
                }
            }
            const tile_r: u32 = if (rows <= 16) 16 else if (rows <= 32) 32 else 64;
            const nax_p: ?Pipeline = switch (tile_r) {
                16 => if (fuse_relu2) ep.q8_nax_16_relu2 else ep.q8_nax_16_bf16,
                32 => if (fuse_relu2) ep.q8_nax_32_relu2 else ep.q8_nax_32_bf16,
                else => if (fuse_relu2) ep.q8_nax_64_relu2 else ep.q8_nax_64_bf16,
            };
            if (nax_p) |np| {
                enc.setPipeline(np);
                enc.setRef(x, 0);
                enc.setRef(m.codes, 1);
                enc.setRef(m.scales, 2);
                enc.setRef(y, 3);
                enc.setValue(params, 4);
                enc.dispatchGroups(.{ .width = (m.n + 31) / 32, .height = (rows + tile_r - 1) / tile_r, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                return;
            }
            enc.setPipeline(if (fuse_relu2) ep.q8_mma_relu2 else ep.q8_mma_bf16);
            enc.setRef(x, 0);
            enc.setRef(m.codes, 1);
            enc.setRef(m.scales, 2);
            enc.setRef(y, 3);
            enc.setValue(params, 4);
            enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = (rows + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
    }

    fn dispatchBf16(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Bf16Matrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
        const params = AffineParams{
            .rows = rows,
            .N = m.n,
            .K = m.k,
            .ldx = ldx,
            .ldo = ldo,
            .bits = 0,
            .gs = 0,
            .sb_dtype = 0,
            .add_res = if (add_residual) 1 else 0,
        };
        if (rows == 1) {
            enc.setPipeline(self.p.bf16_linear_mv1);
            enc.setRef(x, 0);
            enc.setRef(m.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(self.p.bf16_linear_mm);
            enc.setRef(x, 0);
            enc.setRef(m.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
    }

    fn dispatchTfq3FwhtX(self: *const Model, enc: *mtl.Encoder, x: BufferRef, k: u32, ldx: u32, rows: u32) void {
        const tp = self.p.tfq3.?;
        const xrot = self.tfq3_xrot_buf.?;
        const dims = Tfq3Dims{
            .rows = rows,
            .n = 0,
            .k = k,
            .ldx = ldx,
            .ldo = 0,
            .sr_split = 0,
            .ksplit = 1,
            .add_res = 0,
        };
        enc.setPipeline(tp.fwht_x);
        enc.setRef(x, 0);
        enc.setBuffer(xrot, 0, 1);
        enc.setValue(dims, 2);
        enc.dispatchGroups(.{ .width = k / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
    }

    fn dispatchTfq3Rotated(self: *const Model, enc: *mtl.Encoder, m: Tfq3Matrix, y: BufferRef, ldo: u32, rows: u32, add_residual: bool) bool {
        const tp = self.p.tfq3.?;
        const xrot = self.tfq3_xrot_buf.?;
        const bi: usize = m.bits - 3;
        const add_r: u32 = if (add_residual) 1 else 0;

        if (rows <= 4) {
            const n_bc = m.k / 128;
            const yr_need: usize = 8 * @as(usize, rows) * @as(usize, m.n);
            const use_2dsk8 = (n_bc >= 8 and m.n <= 8192 and m.k >= 2048 and yr_need <= self.tfq3_yr_elems);
            if (use_2dsk8) {
                const yr = self.tfq3_yr_buf.?;
                const dims = Tfq3Dims{
                    .rows = rows,
                    .n = m.n,
                    .k = m.k,
                    .ldx = m.k,
                    .ldo = ldo,
                    .sr_split = m.sr_split,
                    .ksplit = 8,
                    .add_res = add_r,
                };
                const pso = if (rows == 1) tp.dec_2dsk8_1[bi] else if (rows == 2) tp.dec_2dsk8_2[bi] else tp.dec_2dsk8_4[bi];
                enc.setPipeline(pso);
                enc.setRef(m.words, 0);
                enc.setRef(m.scales, 1);
                enc.setRef(m.tables, 2);
                enc.setBuffer(xrot, 0, 3);
                enc.setBuffer(yr, 0, 4);
                enc.setValue(dims, 5);
                enc.dispatchGroups(.{ .width = m.n / 32, .height = 8, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(tp.fwht_y);
                enc.setBuffer(yr, 0, 0);
                enc.setRef(y, 1);
                enc.setValue(dims, 2);
                enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                return true;
            } else {
                const dims = Tfq3Dims{
                    .rows = rows,
                    .n = m.n,
                    .k = m.k,
                    .ldx = m.k,
                    .ldo = ldo,
                    .sr_split = m.sr_split,
                    .ksplit = 1,
                    .add_res = add_r,
                };
                const pso = if (rows == 1) tp.dec_fused1[bi] else if (rows == 2) tp.dec_fused2[bi] else tp.dec_fused4[bi];
                enc.setPipeline(pso);
                enc.setRef(m.words, 0);
                enc.setRef(m.scales, 1);
                enc.setRef(m.tables, 2);
                enc.setBuffer(xrot, 0, 3);
                enc.setRef(y, 4);
                enc.setValue(dims, 5);
                enc.dispatchGroups(.{ .width = m.n / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                return false;
            }
        } else {
            const dims = Tfq3Dims{
                .rows = rows,
                .n = m.n,
                .k = m.k,
                .ldx = m.k,
                .ldo = ldo,
                .sr_split = m.sr_split,
                .ksplit = 1,
                .add_res = add_r,
            };
            enc.setPipeline(tp.prefill[bi]);
            enc.setRef(m.words, 0);
            enc.setRef(m.scales, 1);
            enc.setRef(m.tables, 2);
            enc.setBuffer(xrot, 0, 3);
            enc.setRef(y, 4);
            enc.setValue(dims, 5);
            enc.dispatchGroups(.{ .width = (rows + 15) / 16, .height = m.n / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return false;
        }
    }

    fn dispatchTfq3(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Tfq3Matrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
        self.dispatchTfq3FwhtX(enc, x, m.k, ldx, rows);
        _ = self.dispatchTfq3Rotated(enc, m, y, ldo, rows, add_residual);
    }

    fn dispatchTfq5(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: Tfq5Matrix, y: BufferRef, ldx: u32, ldo: u32, rows: u32, add_residual: bool) void {
        const tp = self.p.tfq5.?;
        const dummy = self.w.tfq5_store.?.dummyRef();
        const params = Tfq5Params{
            .rows = rows,
            .n = m.n,
            .k = m.k,
            .orig_n = m.orig_n,
            .orig_k = m.orig_k,
            .ldx = ldx,
            .ldo = ldo,
            .rate_x2 = m.rate_x2,
            .has_su = if (m.hasSu()) 1 else 0,
            .has_sv = if (m.hasSv()) 1 else 0,
            .is_mixed = if (m.isMixed()) 1 else 0,
            .add_res = if (add_residual) 1 else 0,
            .ksplit = 1,
            .row_off = 0,
            .k_off = 0,
        };
        if (rows == 1) {
            enc.setPipeline(tp.gemv_bf16);
        } else {
            enc.setPipeline(tp.gemm_bf16);
        }
        enc.setRef(m.words, 0);
        enc.setRef(m.scales, 1);
        enc.setRef(m.su orelse dummy, 2);
        enc.setRef(m.sv orelse dummy, 3);
        enc.setRef(m.lut_fp16, 4);
        enc.setRef(m.rb_rates orelse dummy, 5);
        enc.setRef(m.rb_woffs orelse dummy, 6);
        enc.setRef(x, 7);
        enc.setRef(y, 8);
        enc.setValue(params, 9);
        if (rows == 1) {
            enc.dispatchGroups(.{ .width = m.n / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = m.n / 128, .height = (rows + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
    }


    pub fn dispatchFitqLinear(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: FitqMatrix, y: BufferRef, rows: u32, add_residual: bool) void {
        self.dispatchFitqLinearEx(enc, x, m, y, rows, add_residual, false, false);
    }

    fn dispatchFitqLinearOpt(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: FitqMatrix, y: BufferRef, rows: u32, add_residual: bool, apply_relu2: bool) void {
        self.dispatchFitqLinearEx(enc, x, m, y, rows, add_residual, apply_relu2, false);
    }

    fn fitqEnvU32(name: [*:0]const u8, def: u32) u32 {
        if (std.c.getenv(name)) |v| return std.fmt.parseInt(u32, std.mem.span(v), 10) catch def;
        return def;
    }

    fn fitqCtgDivN(code_id: u32) u32 {
        return switch (code_id) {
            3 => 16,
            4, 6 => 64,
            else => 32,
        };
    }

    fn fitqPickSk(raw: u32, def_v: u32, k: u32, shift: u5, rows: u32, n: u32, buf_len: usize) u32 {
        var sk: u32 = if (raw >= 1 and raw <= 16 and ((k >> shift) % raw) == 0) raw else def_v;
        while (sk > 1 and (@as(usize, rows) * sk * n * 4 > buf_len or ((k >> shift) % sk) != 0)) {
            sk >>= 1;
        }
        return @max(@as(u32, 1), sk);
    }

    fn fitqUseF16X(rows: u32) bool {
        if (rows > 16) return false;
        const mode = fitqEnvU32("ERGO_FITQ_V9_F16X", 1);
        return (mode == 1) or (mode == 2 and rows == 1) or (mode == 3 and rows >= 2);
    }

    fn dispatchFitqPlain8R1(self: *const Model, enc: *mtl.Encoder, ff: FitqFastPipes, m: FitqMatrix, x_f32_buf: Buffer, x_bf16_buf: Buffer, y_f32_buf: Buffer, y_bf16: BufferRef, direct_bf16: bool) u32 {
        _ = self;
        const p8_mode = fitqEnvU32("ERGO_FITQ_PLAIN8_V5", 0);
        const v7_bf16x = (fitqEnvU32("ERGO_FITQ_V7_BF16X", 1) != 0);
        const v8_p8 = fitqEnvU32("ERGO_FITQ_V8_PLAIN8", 1);
        const f16x = fitqUseF16X(1);
        if (f16x) {
            const p8_u4 = (fitqEnvU32("ERGO_FITQ_V11_P8_U4", 0) != 0);
            const dp = FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = if (direct_bf16) 1 else m.rot_out };
            const pso = if (p8_u4)
                (if (direct_bf16) ff.plain8_r1_v11_u4_lmhead else ff.plain8_r1_v11_u4_f32)
            else
                (if (direct_bf16) ff.plain8_r1_v9_f16_lmhead else ff.plain8_r1_v9_f16_f32);
            enc.setPipeline(pso);
            enc.setRef(m.weights, 0);
            enc.setRef(m.s_row, 1);
            enc.setBuffer(x_bf16_buf, 0, 2);
            enc.setBuffer(y_f32_buf, 0, 3);
            enc.setRef(y_bf16, 4);
            enc.setValue(dp, 5);
            enc.dispatchGroups(.{ .width = m.n / 2, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            return 1;
        }
        if (v8_p8 >= 2 and !direct_bf16 and m.n <= 32768) {
            const sk: u32 = if (v8_p8 == 4) 4 else 2;
            const dp_sk = FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = sk, .unit = 1.0, .rot_out = m.rot_out };
            enc.setPipeline(if (v7_bf16x) ff.plain8_r1_v8_sk_bf16x else ff.plain8_r1_v8_sk_f32x);
            enc.setRef(m.weights, 0);
            enc.setBuffer(x_f32_buf, 0, 1);
            enc.setBuffer(x_bf16_buf, 0, 2);
            enc.setBuffer(y_f32_buf, 0, 3);
            enc.setValue(dp_sk, 4);
            enc.dispatchGroups(.{ .width = m.n / 4, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return sk;
        }
        const dp = FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = if (direct_bf16) 1 else m.rot_out };
        if (v8_p8 >= 1) {
            const pso = if (v7_bf16x)
                (if (direct_bf16) ff.plain8_r1_v8_bf16x_lmhead else ff.plain8_r1_v8_bf16x_f32)
            else
                (if (direct_bf16) ff.plain8_r1_v8_f32x_lmhead else ff.plain8_r1_v8_f32x_f32);
            enc.setPipeline(pso);
            enc.setRef(m.weights, 0);
            enc.setRef(m.s_row, 1);
            enc.setBuffer(x_f32_buf, 0, 2);
            enc.setBuffer(x_bf16_buf, 0, 3);
            enc.setBuffer(y_f32_buf, 0, 4);
            enc.setRef(y_bf16, 5);
            enc.setValue(dp, 6);
            enc.dispatchGroups(.{ .width = m.n / 2, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            return 1;
        }
        if (v7_bf16x) {
            enc.setPipeline(if (direct_bf16) ff.plain8_r1_bf16x_lmhead else ff.plain8_r1_bf16x_f32);
            enc.setRef(m.weights, 0);
            enc.setRef(m.s_row, 1);
            enc.setBuffer(x_bf16_buf, 0, 2);
            enc.setBuffer(y_f32_buf, 0, 3);
            enc.setRef(y_bf16, 4);
            enc.setValue(dp, 5);
            enc.dispatchGroups(.{ .width = m.n / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (p8_mode == 4 and (m.n & 15) == 0) {
            enc.setPipeline(if (direct_bf16) ff.plain8_r1_4row_lmhead else ff.plain8_r1_4row_f32);
            enc.setRef(m.weights, 0);
            enc.setRef(m.s_row, 1);
            enc.setBuffer(x_f32_buf, 0, 2);
            enc.setBuffer(y_f32_buf, 0, 3);
            enc.setRef(y_bf16, 4);
            enc.setValue(dp, 5);
            enc.dispatchGroups(.{ .width = (m.n + 15) / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (p8_mode == 2 and (m.n & 7) == 0) {
            enc.setPipeline(if (direct_bf16) ff.plain8_r1_2row_lmhead else ff.plain8_r1_2row_f32);
            enc.setRef(m.weights, 0);
            enc.setRef(m.s_row, 1);
            enc.setBuffer(x_f32_buf, 0, 2);
            enc.setBuffer(y_f32_buf, 0, 3);
            enc.setRef(y_bf16, 4);
            enc.setValue(dp, 5);
            enc.dispatchGroups(.{ .width = (m.n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(if (direct_bf16) ff.plain8_r1_lmhead else ff.plain8_r1_f32);
            enc.setRef(m.weights, 0);
            enc.setRef(m.s_row, 1);
            enc.setBuffer(x_f32_buf, 0, 2);
            if (direct_bf16) enc.setRef(y_bf16, 3) else enc.setBuffer(y_f32_buf, 0, 3);
            enc.setValue(dp, 4);
            enc.dispatchGroups(.{ .width = m.n / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        return 1;
    }

    // Matmul-only helper for overlapped shared_up / shared_down (writes fitq_sh_part_buf, returns split_k used)
    fn dispatchFitqSharedMatmul(self: *const Model, enc: *mtl.Encoder, ff: FitqFastPipes, m: FitqMatrix, x_f32_buf: Buffer, x_bf16_buf: Buffer, rows: u32) u32 {
        const dummy = self.w.fitq_store.?.dummyRef();
        const v7_ctg = (fitqEnvU32("ERGO_FITQ_V7_CONTIG", 1) != 0);
        const v7_bf16x = (fitqEnvU32("ERGO_FITQ_V7_BF16X", 1) != 0);
        const p8_r8_reg = (fitqEnvU32("ERGO_FITQ_PLAIN8_R8_REG", 1) != 0);
        const v8_ctg64 = (fitqEnvU32("ERGO_FITQ_V8_CTG64", 1) != 0);
        const v8_pkr8 = fitqEnvU32("ERGO_FITQ_V8_PACKED_R8", 3);
        const f16x = fitqUseF16X(rows);
        if (rows == 1) {
            if (m.is_plain8) {
                return self.dispatchFitqPlain8R1(enc, ff, m, x_f32_buf, x_bf16_buf, self.fitq_sh_part_buf, dummy, false);
            }
            const ci: usize = m.code_id - 2;
            const def_sk: u32 = if (v7_ctg) 8 else if (m.k >= 8192) 8 else 4;
            const raw_sk: u32 = fitqEnvU32("ERGO_FITQ_DENSE_SK", def_sk);
            const sk: u32 = if (raw_sk >= 1 and raw_sk <= 16 and ((m.k >> 4) % raw_sk) == 0) raw_sk else def_sk;
            if (f16x) {
                if (v8_ctg64 and (m.code_id == 4 or m.code_id == 6)) {
                    const ctg_v11 = (fitqEnvU32("ERGO_FITQ_V11_T3_COAL", 0) != 0);
                    enc.setPipeline(if (ctg_v11) (if (m.code_id == 4) ff.packed_r1_ctg64_f16_v11_t4 else ff.packed_r1_ctg64_f16_v11_t6) else (if (m.code_id == 4) ff.packed_r1_ctg64_f16_t4 else ff.packed_r1_ctg64_f16_t6));
                    enc.setRef(m.weights, 0);
                    enc.setBuffer(x_bf16_buf, 0, 1);
                    enc.setBuffer(self.fitq_sh_part_buf, 0, 2);
                    enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                    enc.dispatchGroups(.{ .width = m.n / 32, .height = sk, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                } else {
                    enc.setPipeline(ff.packed_r1_ctg_f16[ci]);
                    enc.setRef(m.weights, 0);
                    enc.setBuffer(x_bf16_buf, 0, 1);
                    enc.setBuffer(self.fitq_sh_part_buf, 0, 2);
                    enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                    enc.dispatchGroups(.{ .width = m.n / fitqCtgDivN(m.code_id), .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            } else if (v7_ctg) {
                if (v8_ctg64 and (m.code_id == 4 or m.code_id == 6)) {
                    const pso = if (m.code_id == 4)
                        (if (v7_bf16x) ff.packed_r1_ctg64_bf16_t4 else ff.packed_r1_ctg64_f32_t4)
                    else
                        (if (v7_bf16x) ff.packed_r1_ctg64_bf16_t6 else ff.packed_r1_ctg64_f32_t6);
                    enc.setPipeline(pso);
                    enc.setRef(m.weights, 0);
                    enc.setBuffer(x_f32_buf, 0, 1);
                    enc.setBuffer(x_bf16_buf, 0, 2);
                    enc.setBuffer(self.fitq_sh_part_buf, 0, 3);
                    enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 4);
                    enc.dispatchGroups(.{ .width = m.n / 32, .height = sk, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                } else {
                    enc.setPipeline(if (v7_bf16x) ff.packed_r1_ctg_bf16[ci] else ff.packed_r1_ctg_f32[ci]);
                    enc.setRef(m.weights, 0);
                    enc.setBuffer(x_f32_buf, 0, 1);
                    enc.setBuffer(x_bf16_buf, 0, 2);
                    enc.setBuffer(self.fitq_sh_part_buf, 0, 3);
                    enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 4);
                    enc.dispatchGroups(.{ .width = m.n / fitqCtgDivN(m.code_id), .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            } else {
                enc.setPipeline(ff.packed_r1_sk[ci]);
                enc.setRef(m.weights, 0);
                enc.setBuffer(x_f32_buf, 0, 1);
                enc.setBuffer(self.fitq_sh_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = m.n / 128, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            return sk;
        }
        const raw_nsk: u32 = fitqEnvU32("ERGO_FITQ_NAX16_SK", 16);
        const nax_sk: u32 = fitqPickSk(raw_nsk, 8, m.k, 7, rows, m.n, self.fitq_sh_part_buf.len);
        if (m.is_plain8) {
            const p8_nax_mode = fitqEnvU32("ERGO_FITQ_V10_P8_NAX", 3);
            const use_p8_nax_f16 = f16x and ((p8_nax_mode == 2) or (p8_nax_mode == 1 and rows >= 5) or (p8_nax_mode == 3 and rows >= 9));
            if (use_p8_nax_f16) {
                enc.setPipeline(ff.plain8_nax16_sk_f16);
                enc.setRef(m.weights, 0);
                enc.setBuffer(x_bf16_buf, 0, 1);
                enc.setBuffer(self.fitq_sh_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = nax_sk, .unit = 1.0, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = nax_sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                return nax_sk;
            } else if (f16x or p8_r8_reg) {
                const p8_sk: u32 = fitqPickSk(fitqEnvU32("ERGO_FITQ_P8_REG_SK", 2), 2, m.k, 7, rows, m.n, self.fitq_sh_part_buf.len);
                enc.setPipeline(if (f16x) ff.plain8_r2_16_reg_f16 else ff.plain8_r2_16_reg);
                enc.setRef(m.weights, 0);
                enc.setBuffer(x_bf16_buf, 0, 1);
                enc.setBuffer(self.fitq_sh_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = p8_sk, .unit = 1.0, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = p8_sk, .depth = (rows + 7) / 8 }, .{ .width = 128, .height = 1, .depth = 1 });
                return p8_sk;
            } else {
                enc.setPipeline(ff.plain8_nax16_sk);
                enc.setRef(m.weights, 0);
                enc.setBuffer(x_bf16_buf, 0, 1);
                enc.setBuffer(self.fitq_sh_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = nax_sk, .unit = 1.0, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = nax_sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                return nax_sk;
            }
        } else {
            const use_pkr8 = (v8_pkr8 == 1 or (v8_pkr8 == 2 and rows <= 8) or (v8_pkr8 == 3 and rows <= 4)) and (m.code_id >= 4 and m.code_id <= 6);
            if (use_pkr8) {
                const pk_sk: u32 = fitqPickSk(fitqEnvU32("ERGO_FITQ_PK_CTG_SK", 8), 8, m.k, 7, rows, m.n, self.fitq_sh_part_buf.len);
                const pso = if (f16x)
                    (if (m.code_id == 4) ff.packed_r2_16_ctg_f16_t4 else if (m.code_id == 5) ff.packed_r2_16_ctg_f16_t5 else ff.packed_r2_16_ctg_f16_t6)
                else
                    (if (m.code_id == 4) ff.packed_r2_16_ctg_t4 else if (m.code_id == 5) ff.packed_r2_16_ctg_t5 else ff.packed_r2_16_ctg_t6);
                const tgw: u32 = if (m.code_id == 5) 128 else 64;
                enc.setPipeline(pso);
                enc.setRef(m.weights, 0);
                enc.setBuffer(x_bf16_buf, 0, 1);
                enc.setBuffer(self.fitq_sh_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = pk_sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = m.n / 32, .height = pk_sk, .depth = (rows + 7) / 8 }, .{ .width = tgw, .height = 1, .depth = 1 });
                return pk_sk;
            } else if (f16x and m.code_id >= 4 and m.code_id <= 6) {
                const pso = if (m.code_id == 4) ff.packed_nax16_sk_f16_t4 else if (m.code_id == 5) ff.packed_nax16_sk_f16_t5 else ff.packed_nax16_sk_f16_t6;
                enc.setPipeline(pso);
                enc.setRef(m.weights, 0);
                enc.setBuffer(x_bf16_buf, 0, 1);
                enc.setBuffer(self.fitq_sh_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = nax_sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = m.n / 64, .height = nax_sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                const ci: usize = m.code_id - 2;
                enc.setPipeline(ff.packed_nax16_sk[ci]);
                enc.setRef(m.weights, 0);
                enc.setBuffer(x_bf16_buf, 0, 1);
                enc.setBuffer(self.fitq_sh_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = nax_sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = m.n / 64, .height = nax_sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
        }
        return nax_sk;
    }

    fn dispatchFitqFaMergeRht(self: *const Model, enc: *mtl.Encoder, ff: FitqFastPipes, wo_m: FitqMatrix, rows: u32, num_heads: u32, split_k: u32, h128_v: u32) void {
        const dummy = self.w.fitq_store.?.dummyRef();
        const v7_bf16x = (fitqEnvU32("ERGO_FITQ_V7_BF16X", 1) != 0);
        const f16x = fitqUseF16X(rows);
        const fast_rht = (fitqEnvU32("ERGO_FITQ_V10_FAST_RHT", 0) != 0);
        if (f16x and fast_rht) {
            enc.setPipeline(ff.fa_merge_rht_f16_v10);
            enc.setBuffer(self.ergo_attn_part_o_buf, 0, 0);
            enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 1);
            enc.setRef(wo_m.sign_in orelse dummy, 2);
            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
            enc.setValue(FitqFaMergeRhtParams{
                .rows = rows,
                .num_heads = num_heads,
                .split_k = split_k,
                .h128_v = h128_v,
                .has_sign = if (wo_m.sign_in != null) 1 else 0,
            }, 5);
            enc.dispatchGroups(.{ .width = num_heads / 8, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            return;
        }
        enc.setPipeline(if (f16x) ff.fa_merge_rht_f16 else if (rows == 1 and !v7_bf16x) ff.fa_merge_rht_f32 else ff.fa_merge_rht_bf16);
        enc.setBuffer(self.ergo_attn_part_o_buf, 0, 0);
        enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 1);
        enc.setRef(wo_m.sign_in orelse dummy, 2);
        enc.setBuffer(self.fitq_x_f32_buf, 0, 3);
        enc.setBuffer(self.fitq_x_bf16_buf, 0, 4);
        enc.setBuffer(self.fitq_blk_sums_buf, 0, 5);
        enc.setValue(FitqFaMergeRhtParams{
            .rows = rows,
            .num_heads = num_heads,
            .split_k = split_k,
            .h128_v = h128_v,
            .has_sign = if (wo_m.sign_in != null) 1 else 0,
        }, 6);
        enc.dispatchGroups(.{ .width = num_heads / 8, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    const FitqWqkvMatmulRes = struct {
        part: Buffer,
        sk: u32,
        code_id: u32,
    };

    // v9 Matmul-only helper for fused wqkv_reduce_rht_qk_norm (rows <= 16, rot_in=1024, rot_out=128)
    fn dispatchFitqWqkvMatmul(self: *const Model, enc: *mtl.Encoder, ff: FitqFastPipes, x: BufferRef, m: FitqMatrix, rows: u32, pre_rotated: bool) FitqWqkvMatmulRes {
        const dummy = self.w.fitq_store.?.dummyRef();
        const n_kblks: u32 = m.k >> 10;
        const has_in_sign: u32 = if (m.sign_in != null) 1 else 0;
        const v7_ctg = (fitqEnvU32("ERGO_FITQ_V7_CONTIG", 1) != 0);
        const v7_bf16x = (fitqEnvU32("ERGO_FITQ_V7_BF16X", 1) != 0);
        const p8_r8_reg = (fitqEnvU32("ERGO_FITQ_PLAIN8_R8_REG", 1) != 0);
        const v8_ctg64 = (fitqEnvU32("ERGO_FITQ_V8_CTG64", 1) != 0);
        const v8_pkr8 = fitqEnvU32("ERGO_FITQ_V8_PACKED_R8", 3);
        const f16x = fitqUseF16X(rows);

        if (!pre_rotated) {
            enc.setPipeline(if (f16x) ff.rht_in_f16 else if (rows == 1 and !v7_bf16x) ff.rht_in_f32 else ff.rht_in_bf16);
            enc.setRef(x, 0);
            enc.setRef(m.sign_in orelse dummy, 1);
            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
            enc.setValue(FitqFastRhtParams{ .rows = rows, .dim = m.k, .has_sign = has_in_sign, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
            enc.dispatchGroups(.{ .width = n_kblks, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        if (rows == 1) {
            if (m.is_plain8) {
                const v8_p8_sk_want = !f16x and fitqEnvU32("ERGO_FITQ_V8_PLAIN8", 1) >= 2 and m.n <= 32768;
                const dst_buf = if (v8_p8_sk_want) self.ergo_moe_part_buf else self.fitq_y_f32_buf;
                const p8_sk = self.dispatchFitqPlain8R1(enc, ff, m, self.fitq_x_f32_buf, self.fitq_x_bf16_buf, dst_buf, dummy, false);
                return .{ .part = dst_buf, .sk = p8_sk, .code_id = if (p8_sk == 1) 8 else 7 };
            }
            const ci: usize = m.code_id - 2;
            const def_sk: u32 = if (v7_ctg) 8 else if (m.k >= 8192) 8 else 4;
            const raw_sk: u32 = fitqEnvU32("ERGO_FITQ_DENSE_SK", def_sk);
            const sk: u32 = if (raw_sk >= 1 and raw_sk <= 16 and ((m.k >> 4) % raw_sk) == 0) raw_sk else def_sk;
            if (f16x) {
                if (v8_ctg64 and (m.code_id == 4 or m.code_id == 6)) {
                    const ctg_v11 = (fitqEnvU32("ERGO_FITQ_V11_T3_COAL", 0) != 0);
                    enc.setPipeline(if (ctg_v11) (if (m.code_id == 4) ff.packed_r1_ctg64_f16_v11_t4 else ff.packed_r1_ctg64_f16_v11_t6) else (if (m.code_id == 4) ff.packed_r1_ctg64_f16_t4 else ff.packed_r1_ctg64_f16_t6));
                    enc.setRef(m.weights, 0);
                    enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                    enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                    enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                    enc.dispatchGroups(.{ .width = m.n / 32, .height = sk, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                } else {
                    enc.setPipeline(ff.packed_r1_ctg_f16[ci]);
                    enc.setRef(m.weights, 0);
                    enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                    enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                    enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                    enc.dispatchGroups(.{ .width = m.n / fitqCtgDivN(m.code_id), .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            } else if (v7_ctg) {
                if (v8_ctg64 and (m.code_id == 4 or m.code_id == 6)) {
                    const pso = if (m.code_id == 4)
                        (if (v7_bf16x) ff.packed_r1_ctg64_bf16_t4 else ff.packed_r1_ctg64_f32_t4)
                    else
                        (if (v7_bf16x) ff.packed_r1_ctg64_bf16_t6 else ff.packed_r1_ctg64_f32_t6);
                    enc.setPipeline(pso);
                    enc.setRef(m.weights, 0);
                    enc.setBuffer(self.fitq_x_f32_buf, 0, 1);
                    enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                    enc.setBuffer(self.ergo_moe_part_buf, 0, 3);
                    enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 4);
                    enc.dispatchGroups(.{ .width = m.n / 32, .height = sk, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                } else {
                    enc.setPipeline(if (v7_bf16x) ff.packed_r1_ctg_bf16[ci] else ff.packed_r1_ctg_f32[ci]);
                    enc.setRef(m.weights, 0);
                    enc.setBuffer(self.fitq_x_f32_buf, 0, 1);
                    enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                    enc.setBuffer(self.ergo_moe_part_buf, 0, 3);
                    enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 4);
                    enc.dispatchGroups(.{ .width = m.n / fitqCtgDivN(m.code_id), .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            } else {
                enc.setPipeline(ff.packed_r1_sk[ci]);
                enc.setRef(m.weights, 0);
                enc.setBuffer(self.fitq_x_f32_buf, 0, 1);
                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = m.n / 128, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            return .{ .part = self.ergo_moe_part_buf, .sk = sk, .code_id = m.code_id };
        }

        const raw_nsk: u32 = fitqEnvU32("ERGO_FITQ_NAX16_SK", 16);
        const nax_sk: u32 = fitqPickSk(raw_nsk, 8, m.k, 7, rows, m.n, self.ergo_moe_part_buf.len);
        if (m.is_plain8) {
            const p8_nax_mode = fitqEnvU32("ERGO_FITQ_V10_P8_NAX", 3);
            const use_p8_nax_f16 = f16x and ((p8_nax_mode == 2) or (p8_nax_mode == 1 and rows >= 5) or (p8_nax_mode == 3 and rows >= 9));
            if (use_p8_nax_f16) {
                enc.setPipeline(ff.plain8_nax16_sk_f16);
                enc.setRef(m.weights, 0);
                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = nax_sk, .unit = 1.0, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = nax_sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                return .{ .part = self.ergo_moe_part_buf, .sk = nax_sk, .code_id = 7 };
            } else if (f16x or p8_r8_reg) {
                const p8_sk: u32 = fitqPickSk(fitqEnvU32("ERGO_FITQ_P8_REG_SK", 2), 2, m.k, 7, rows, m.n, self.ergo_moe_part_buf.len);
                enc.setPipeline(if (f16x) ff.plain8_r2_16_reg_f16 else ff.plain8_r2_16_reg);
                enc.setRef(m.weights, 0);
                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = p8_sk, .unit = 1.0, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = p8_sk, .depth = (rows + 7) / 8 }, .{ .width = 128, .height = 1, .depth = 1 });
                return .{ .part = self.ergo_moe_part_buf, .sk = p8_sk, .code_id = 7 };
            } else {
                enc.setPipeline(ff.plain8_nax16_sk);
                enc.setRef(m.weights, 0);
                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = nax_sk, .unit = 1.0, .rot_out = m.rot_out }, 3);
                enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = nax_sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                return .{ .part = self.ergo_moe_part_buf, .sk = nax_sk, .code_id = 7 };
            }
        }
        const use_pkr8 = (v8_pkr8 == 1 or (v8_pkr8 == 2 and rows <= 8) or (v8_pkr8 == 3 and rows <= 4)) and (m.code_id >= 4 and m.code_id <= 6);
        if (use_pkr8) {
            const pk_sk: u32 = fitqPickSk(fitqEnvU32("ERGO_FITQ_PK_CTG_SK", 8), 8, m.k, 7, rows, m.n, self.ergo_moe_part_buf.len);
            const pso = if (f16x)
                (if (m.code_id == 4) ff.packed_r2_16_ctg_f16_t4 else if (m.code_id == 5) ff.packed_r2_16_ctg_f16_t5 else ff.packed_r2_16_ctg_f16_t6)
            else
                (if (m.code_id == 4) ff.packed_r2_16_ctg_t4 else if (m.code_id == 5) ff.packed_r2_16_ctg_t5 else ff.packed_r2_16_ctg_t6);
            const tgw: u32 = if (m.code_id == 5) 128 else 64;
            enc.setPipeline(pso);
            enc.setRef(m.weights, 0);
            enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
            enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
            enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = pk_sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
            enc.dispatchGroups(.{ .width = m.n / 32, .height = pk_sk, .depth = (rows + 7) / 8 }, .{ .width = tgw, .height = 1, .depth = 1 });
            return .{ .part = self.ergo_moe_part_buf, .sk = pk_sk, .code_id = m.code_id };
        } else if (f16x and m.code_id >= 4 and m.code_id <= 6) {
            const pso = if (m.code_id == 4) ff.packed_nax16_sk_f16_t4 else if (m.code_id == 5) ff.packed_nax16_sk_f16_t5 else ff.packed_nax16_sk_f16_t6;
            enc.setPipeline(pso);
            enc.setRef(m.weights, 0);
            enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
            enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
            enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = nax_sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
            enc.dispatchGroups(.{ .width = m.n / 64, .height = nax_sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            const ci: usize = m.code_id - 2;
            enc.setPipeline(ff.packed_nax16_sk[ci]);
            enc.setRef(m.weights, 0);
            enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
            enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
            enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = nax_sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
            enc.dispatchGroups(.{ .width = m.n / 64, .height = nax_sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        return .{ .part = self.ergo_moe_part_buf, .sk = nax_sk, .code_id = m.code_id };
    }

    fn dispatchFitqLinearEx(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: FitqMatrix, y: BufferRef, rows: u32, add_residual: bool, apply_relu2: bool, pre_rotated: bool) void {
        self.dispatchFitqLinearExSq(enc, x, m, y, rows, add_residual, apply_relu2, pre_rotated, null);
    }

    fn dispatchFitqLinearExSq(self: *const Model, enc: *mtl.Encoder, x: BufferRef, m: FitqMatrix, y: BufferRef, rows: u32, add_residual: bool, apply_relu2: bool, pre_rotated: bool, sq_out_off: ?usize) void {
        const fp = self.p.fitq.?;
        const dummy = self.w.fitq_store.?.dummyRef();

        // Fast Metal 4 Zero-Divergence Row16 Split-K + Apple M5 NAX path!
        if (fp.fast) |ff| {
            const ok_shape = (m.rot_in == 1024) and ((m.k & 1023) == 0) and ((m.n & 127) == 0) and
                (m.rot_out == 128 or (m.rot_out == 1 and m.is_plain8)) and
                (m.is_plain8 or (m.code_id >= 2 and m.code_id <= 6));
            if (ok_shape) {
                const n_kblks: u32 = m.k >> 10;
                const has_in_sign: u32 = if (m.sign_in != null) 1 else 0;
                const has_out_sign: u32 = if (m.out_signs != null and m.rot_out == 128) 1 else 0;
                const r2_flag: u32 = if (apply_relu2) 1 else 0;
                const add_flag: u32 = if (add_residual) 1 else 0;

                const v7_ctg = (fitqEnvU32("ERGO_FITQ_V7_CONTIG", 1) != 0);
                const v7_bf16x = (fitqEnvU32("ERGO_FITQ_V7_BF16X", 1) != 0);
                const p8_r8_reg = (fitqEnvU32("ERGO_FITQ_PLAIN8_R8_REG", 1) != 0);
                const v8_ctg64 = (fitqEnvU32("ERGO_FITQ_V8_CTG64", 1) != 0);
                const v8_pkr8 = fitqEnvU32("ERGO_FITQ_V8_PACKED_R8", 3);
                const f16x = fitqUseF16X(rows);

                if (rows == 1) {
                    if (!pre_rotated) {
                        // 1. 1-barrier 1024-pt RHT_in -> F16, BF16, or F32 + blk_sums
                        enc.setPipeline(if (f16x) ff.rht_in_f16 else if (v7_bf16x) ff.rht_in_bf16 else ff.rht_in_f32);
                        enc.setRef(x, 0);
                        enc.setRef(m.sign_in orelse dummy, 1);
                        enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                        enc.setValue(FitqFastRhtParams{ .rows = 1, .dim = m.k, .has_sign = has_in_sign, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                        enc.dispatchGroups(.{ .width = n_kblks, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    if (m.is_plain8) {
                        if (m.rot_out == 1 and !add_residual and !apply_relu2) {
                            _ = self.dispatchFitqPlain8R1(enc, ff, m, self.fitq_x_f32_buf, self.fitq_x_bf16_buf, self.fitq_y_f32_buf, y, true);
                            return;
                        }
                        const v8_p8_sk_want = !f16x and fitqEnvU32("ERGO_FITQ_V8_PLAIN8", 1) >= 2 and m.n <= 32768;
                        const p8_sk = self.dispatchFitqPlain8R1(enc, ff, m, self.fitq_x_f32_buf, self.fitq_x_bf16_buf, if (v8_p8_sk_want) self.ergo_moe_part_buf else self.fitq_y_f32_buf, dummy, false);
                        enc.barrier();

                        if (p8_sk > 1) {
                            if (sq_out_off) |soff| {
                                enc.setPipeline(ff.dense_reduce_rht_sq);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                enc.setRef(m.s_row, 1);
                                enc.setRef(m.out_signs orelse dummy, 2);
                                enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                                enc.setRef(y, 4);
                                enc.setValue(FitqFastRhtParams{ .rows = n_kblks, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = p8_sk, .code_id = 7, .unit = 1.0 }, 5);
                                enc.setBuffer(self.fitq_sq_part_buf, soff, 6);
                            } else {
                                enc.setPipeline(ff.dense_reduce_rht);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                enc.setRef(m.s_row, 1);
                                enc.setRef(m.out_signs orelse dummy, 2);
                                enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                                enc.setRef(y, 4);
                                enc.setValue(FitqFastRhtParams{ .rows = n_kblks, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = p8_sk, .code_id = 7, .unit = 1.0 }, 5);
                            }
                            enc.dispatchGroups(.{ .width = m.n / 128, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            return;
                        }
                        if (sq_out_off) |soff| {
                            enc.setPipeline(ff.rht_out_128_bf16_sq);
                            enc.setBuffer(self.fitq_y_f32_buf, 0, 0);
                            enc.setRef(m.out_signs orelse dummy, 1);
                            enc.setRef(y, 2);
                            enc.setValue(FitqFastRhtParams{ .rows = 1, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = 1, .code_id = 7, .unit = 1.0 }, 3);
                            enc.setBuffer(self.fitq_sq_part_buf, soff, 4);
                        } else {
                            enc.setPipeline(ff.rht_out_128_bf16);
                            enc.setBuffer(self.fitq_y_f32_buf, 0, 0);
                            enc.setRef(m.out_signs orelse dummy, 1);
                            enc.setRef(y, 2);
                            enc.setValue(FitqFastRhtParams{ .rows = 1, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = 1, .code_id = 7, .unit = 1.0 }, 3);
                        }
                        enc.dispatchGroups(.{ .width = m.n / 128, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        return;
                    } else {
                        const ci: usize = m.code_id - 2;
                        const def_sk: u32 = if (v7_ctg) 8 else if (m.k >= 8192) 8 else 4;
                        const raw_sk: u32 = fitqEnvU32("ERGO_FITQ_DENSE_SK", def_sk);
                        const sk: u32 = if (raw_sk >= 1 and raw_sk <= 16 and ((m.k >> 4) % raw_sk) == 0) raw_sk else def_sk;
                        if (f16x) {
                            if (v8_ctg64 and (m.code_id == 4 or m.code_id == 6)) {
                                const ctg_v11 = (fitqEnvU32("ERGO_FITQ_V11_T3_COAL", 0) != 0);
                    enc.setPipeline(if (ctg_v11) (if (m.code_id == 4) ff.packed_r1_ctg64_f16_v11_t4 else ff.packed_r1_ctg64_f16_v11_t6) else (if (m.code_id == 4) ff.packed_r1_ctg64_f16_t4 else ff.packed_r1_ctg64_f16_t6));
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                                enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                                enc.dispatchGroups(.{ .width = m.n / 32, .height = sk, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                            } else {
                                enc.setPipeline(ff.packed_r1_ctg_f16[ci]);
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                                enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                                enc.dispatchGroups(.{ .width = m.n / fitqCtgDivN(m.code_id), .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                        } else if (v7_ctg) {
                            if (v8_ctg64 and (m.code_id == 4 or m.code_id == 6)) {
                                const pso = if (m.code_id == 4)
                                    (if (v7_bf16x) ff.packed_r1_ctg64_bf16_t4 else ff.packed_r1_ctg64_f32_t4)
                                else
                                    (if (v7_bf16x) ff.packed_r1_ctg64_bf16_t6 else ff.packed_r1_ctg64_f32_t6);
                                enc.setPipeline(pso);
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_f32_buf, 0, 1);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 3);
                                enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 4);
                                enc.dispatchGroups(.{ .width = m.n / 32, .height = sk, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                            } else {
                                enc.setPipeline(if (v7_bf16x) ff.packed_r1_ctg_bf16[ci] else ff.packed_r1_ctg_f32[ci]);
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_f32_buf, 0, 1);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 3);
                                enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 4);
                                enc.dispatchGroups(.{ .width = m.n / fitqCtgDivN(m.code_id), .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                        } else {
                            enc.setPipeline(ff.packed_r1_sk[ci]);
                            enc.setRef(m.weights, 0);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 1);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                            enc.setValue(FitqDenseParams{ .rows = 1, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                            enc.dispatchGroups(.{ .width = m.n / 128, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        }
                        enc.barrier();

                        if (sq_out_off) |soff| {
                            enc.setPipeline(ff.dense_reduce_rht_sq);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                            enc.setRef(m.s_row, 1);
                            enc.setRef(m.out_signs orelse dummy, 2);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                            enc.setRef(y, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = n_kblks, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = sk, .code_id = m.code_id, .unit = m.unit }, 5);
                            enc.setBuffer(self.fitq_sq_part_buf, soff, 6);
                        } else {
                            enc.setPipeline(ff.dense_reduce_rht);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                            enc.setRef(m.s_row, 1);
                            enc.setRef(m.out_signs orelse dummy, 2);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                            enc.setRef(y, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = n_kblks, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = sk, .code_id = m.code_id, .unit = m.unit }, 5);
                        }
                        enc.dispatchGroups(.{ .width = m.n / 128, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        return;
                    }
                } else if (rows >= 128 and m.rot_out == 128 and std.c.getenv("ERGO_FITQ_NO_I8_PREFILL") == null) {
                    // v14 INT8 x INT8 -> INT32 Apple M5 NAX Prefill (1-pass RHT+I8 + 8-SG NAX256 up to 196 TOPS!)
                    const v14_pp = fitqEnvU32("ERGO_FITQ_V14_PP", 1) != 0;
                    if (v14_pp and m.k <= 8192 and (m.k & 1023) == 0) {
                        enc.setPipeline(ff.rht_in_1024_i8);
                        enc.setRef(x, 0);
                        enc.setRef(m.sign_in orelse dummy, 1);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                        enc.setValue(FitqFastRhtParams{ .rows = rows, .dim = m.k, .has_sign = has_in_sign, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 4);
                        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(ff.rht_in_f32);
                        enc.setRef(x, 0);
                        enc.setRef(m.sign_in orelse dummy, 1);
                        enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                        enc.setValue(FitqFastRhtParams{ .rows = rows, .dim = m.k, .has_sign = has_in_sign, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                        enc.dispatchGroups(.{ .width = n_kblks, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(ff.quant_f32_to_i8);
                        enc.setBuffer(self.fitq_x_f32_buf, 0, 0);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 1); // int8_t X_i8
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 2); // float2(scale, sum_i8)
                        enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = m.code_id, .split_k = 1, .unit = m.unit, .rot_out = m.rot_out }, 3);
                        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    const use_fused_rht = v14_pp and (fitqEnvU32("ERGO_FITQ_V14_FUSED_DENSE", 1) != 0) and (m.n & 127) == 0 and (m.k & 63) == 0 and (m.is_plain8 or m.code_id == 4 or m.code_id == 5);
                    if (use_fused_rht) {
                        const frp = FitqDenseRhtParams{
                            .rows = rows, .n = m.n, .k = m.k,
                            .has_out_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag,
                            .unit = if (m.is_plain8) 1.0 else m.unit,
                        };
                        if (m.is_plain8) {
                            enc.setPipeline(ff.plain8_i8_nax128x128_rht);
                            enc.setRef(m.weights, 0);
                            enc.setRef(m.s_row, 1);
                            enc.setRef(m.out_signs orelse dummy, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setRef(y, 5);
                            enc.setValue(frp, 6);
                            enc.dispatchGroups(.{ .width = m.n / 128, .height = (rows + 127) / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        } else {
                            enc.setPipeline(if (m.code_id == 5) ff.packed_i8_nax128_rht_t5 else ff.packed_i8_nax128_rht_t4);
                            enc.setRef(m.weights, 0);
                            enc.setRef(m.s_row, 1);
                            enc.setRef(m.out_signs orelse dummy, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setRef(y, 5);
                            enc.setValue(frp, 6);
                            enc.dispatchGroups(.{ .width = m.n / 128, .height = (rows + 127) / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        }
                        return;
                    }
                    const use_nax256 = v14_pp and rows >= 256 and (m.is_plain8 or m.code_id != 6);
                    if (m.is_plain8) {
                        enc.setPipeline(if (use_nax256) ff.plain8_i8_nax256 else ff.plain8_i8_nax128);
                        enc.setRef(m.weights, 0);
                        enc.setRef(m.s_row, 1);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 4);
                        enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = m.rot_out }, 5);
                        if (use_nax256) {
                            enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = (rows + 255) / 256, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        } else {
                            enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = (rows + 127) / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        }
                    } else {
                        const ci: usize = m.code_id - 2;
                        enc.setPipeline(if (use_nax256) ff.packed_i8_nax256[ci] else ff.packed_i8_nax128[ci]);
                        enc.setRef(m.weights, 0);
                        enc.setRef(m.s_row, 1);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 4);
                        enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = 1, .unit = m.unit, .rot_out = m.rot_out }, 5);
                        if (use_nax256) {
                            enc.dispatchGroups(.{ .width = m.n / 64, .height = (rows + 255) / 256, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        } else {
                            enc.dispatchGroups(.{ .width = m.n / 64, .height = (rows + 127) / 128, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        }
                    }
                    enc.barrier();

                    if (v14_pp and (m.n & 1023) == 0) {
                        enc.setPipeline(ff.rht_out_128_bf16_8sg);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 0);
                        enc.setRef(m.out_signs orelse dummy, 1);
                        enc.setRef(y, 2);
                        enc.setValue(FitqFastRhtParams{ .rows = rows, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = 1, .code_id = m.code_id, .unit = m.unit }, 3);
                        enc.dispatchGroups(.{ .width = m.n / 1024, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    } else {
                        enc.setPipeline(ff.rht_out_128_bf16);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 0);
                        enc.setRef(m.out_signs orelse dummy, 1);
                        enc.setRef(y, 2);
                        enc.setValue(FitqFastRhtParams{ .rows = rows, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = 1, .code_id = m.code_id, .unit = m.unit }, 3);
                        enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    }
                    return;
                } else {
                    if (!pre_rotated) {
                        // rows >= 2: 1-barrier 1024-pt RHT_in -> F16 or BF16 + blk_sums!
                        enc.setPipeline(if (f16x) ff.rht_in_f16 else ff.rht_in_bf16);
                        enc.setRef(x, 0);
                        enc.setRef(m.sign_in orelse dummy, 1);
                        enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                        enc.setValue(FitqFastRhtParams{ .rows = rows, .dim = m.k, .has_sign = has_in_sign, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                        enc.dispatchGroups(.{ .width = n_kblks, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    const raw_nsk: u32 = fitqEnvU32("ERGO_FITQ_NAX16_SK", 16);
                    const nax16_sk: u32 = fitqPickSk(raw_nsk, 8, m.k, 7, rows, m.n, self.ergo_moe_part_buf.len);
                    if (m.is_plain8) {
                        if (m.rot_out == 1 and !add_residual and !apply_relu2) {
                            if (rows <= 16 and f16x) {
                                enc.setPipeline(ff.plain8_nax16_bf16_f16);
                                enc.setRef(m.weights, 0);
                                enc.setRef(m.s_row, 1);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                                enc.setRef(y, 3);
                                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = 1 }, 4);
                                enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                return;
                            }
                            const pso = if (rows <= 16) ff.plain8_nax16_bf16 else if (rows <= 64) ff.plain8_nax64_bf16 else ff.plain8_nax128_bf16;
                            const bm: u32 = if (rows <= 16) 16 else if (rows <= 64) 64 else 128;
                            enc.setPipeline(pso);
                            enc.setRef(m.weights, 0);
                            enc.setRef(m.s_row, 1);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                            enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
                            enc.setRef(y, 4);
                            enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = 1 }, 5);
                            enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = (rows + bm - 1) / bm, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            return;
                        }
                        if (rows <= 16 and m.n <= 32768) {
                            const p8_nax_mode = fitqEnvU32("ERGO_FITQ_V10_P8_NAX", 3);
                            const use_p8_nax_f16 = f16x and ((p8_nax_mode == 2) or (p8_nax_mode == 1 and rows >= 5) or (p8_nax_mode == 3 and rows >= 9));
                            const sk: u32 = if (!use_p8_nax_f16 and (f16x or p8_r8_reg))
                                fitqPickSk(fitqEnvU32("ERGO_FITQ_P8_REG_SK", 2), 2, m.k, 7, rows, m.n, self.ergo_moe_part_buf.len)
                            else
                                nax16_sk;
                            if (use_p8_nax_f16) {
                                enc.setPipeline(ff.plain8_nax16_sk_f16);
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = sk, .unit = 1.0, .rot_out = m.rot_out }, 3);
                                enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            } else if (f16x or p8_r8_reg) {
                                enc.setPipeline(if (f16x) ff.plain8_r2_16_reg_f16 else ff.plain8_r2_16_reg);
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = sk, .unit = 1.0, .rot_out = m.rot_out }, 3);
                                enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = sk, .depth = (rows + 7) / 8 }, .{ .width = 128, .height = 1, .depth = 1 });
                            } else {
                                enc.setPipeline(ff.plain8_nax16_sk);
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = sk, .unit = 1.0, .rot_out = m.rot_out }, 3);
                                enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            if (sq_out_off) |soff| {
                                enc.setPipeline(ff.dense_reduce_rht_sq);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                enc.setRef(m.s_row, 1);
                                enc.setRef(m.out_signs orelse dummy, 2);
                                enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                                enc.setRef(y, 4);
                                enc.setValue(FitqFastRhtParams{ .rows = n_kblks, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = sk, .code_id = 7, .unit = 1.0 }, 5);
                                enc.setBuffer(self.fitq_sq_part_buf, soff, 6);
                            } else {
                                enc.setPipeline(ff.dense_reduce_rht);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                enc.setRef(m.s_row, 1);
                                enc.setRef(m.out_signs orelse dummy, 2);
                                enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                                enc.setRef(y, 4);
                                enc.setValue(FitqFastRhtParams{ .rows = n_kblks, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = sk, .code_id = 7, .unit = 1.0 }, 5);
                            }
                            enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            return;
                        }
                        const pso = if (rows <= 64) ff.plain8_nax64_f32 else ff.plain8_nax128_f32;
                        const bm: u32 = if (rows <= 64) 64 else 128;
                        enc.setPipeline(pso);
                        enc.setRef(m.weights, 0);
                        enc.setRef(m.s_row, 1);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
                        enc.setRef(y, 4);
                        enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = 0, .code_id = 7, .split_k = 1, .unit = 1.0, .rot_out = m.rot_out }, 5);
                        enc.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = (rows + bm - 1) / bm, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(ff.rht_out_128_bf16);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 0);
                        enc.setRef(m.out_signs orelse dummy, 1);
                        enc.setRef(y, 2);
                        enc.setValue(FitqFastRhtParams{ .rows = rows, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = 1, .code_id = 7, .unit = 1.0 }, 3);
                        enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        return;
                    } else {
                        const ci: usize = m.code_id - 2;
                        if (rows <= 16 and m.n <= 32768) {
                            const use_pkr8 = (v8_pkr8 == 1 or (v8_pkr8 == 2 and rows <= 8) or (v8_pkr8 == 3 and rows <= 4)) and (m.code_id >= 4 and m.code_id <= 6);
                            const sk: u32 = if (use_pkr8)
                                fitqPickSk(fitqEnvU32("ERGO_FITQ_PK_CTG_SK", 8), 8, m.k, 7, rows, m.n, self.ergo_moe_part_buf.len)
                            else
                                nax16_sk;
                            if (use_pkr8) {
                                const pso = if (f16x)
                                    (if (m.code_id == 4) ff.packed_r2_16_ctg_f16_t4 else if (m.code_id == 5) ff.packed_r2_16_ctg_f16_t5 else ff.packed_r2_16_ctg_f16_t6)
                                else
                                    (if (m.code_id == 4) ff.packed_r2_16_ctg_t4 else if (m.code_id == 5) ff.packed_r2_16_ctg_t5 else ff.packed_r2_16_ctg_t6);
                                const tgw: u32 = if (m.code_id == 5) 128 else 64;
                                enc.setPipeline(pso);
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                                enc.dispatchGroups(.{ .width = m.n / 32, .height = sk, .depth = (rows + 7) / 8 }, .{ .width = tgw, .height = 1, .depth = 1 });
                            } else if (f16x and m.code_id >= 4 and m.code_id <= 6) {
                                const pso = if (m.code_id == 4) ff.packed_nax16_sk_f16_t4 else if (m.code_id == 5) ff.packed_nax16_sk_f16_t5 else ff.packed_nax16_sk_f16_t6;
                                enc.setPipeline(pso);
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                                enc.dispatchGroups(.{ .width = m.n / 64, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            } else {
                                enc.setPipeline(ff.packed_nax16_sk[ci]);
                                enc.setRef(m.weights, 0);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 2);
                                enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = sk, .unit = m.unit, .rot_out = m.rot_out }, 3);
                                enc.dispatchGroups(.{ .width = m.n / 64, .height = sk, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            if (sq_out_off) |soff| {
                                enc.setPipeline(ff.dense_reduce_rht_sq);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                enc.setRef(m.s_row, 1);
                                enc.setRef(m.out_signs orelse dummy, 2);
                                enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                                enc.setRef(y, 4);
                                enc.setValue(FitqFastRhtParams{ .rows = n_kblks, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = sk, .code_id = m.code_id, .unit = m.unit }, 5);
                                enc.setBuffer(self.fitq_sq_part_buf, soff, 6);
                            } else {
                                enc.setPipeline(ff.dense_reduce_rht);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                enc.setRef(m.s_row, 1);
                                enc.setRef(m.out_signs orelse dummy, 2);
                                enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                                enc.setRef(y, 4);
                                enc.setValue(FitqFastRhtParams{ .rows = n_kblks, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = sk, .code_id = m.code_id, .unit = m.unit }, 5);
                            }
                            enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            return;
                        }
                        const pso = if (rows <= 64) ff.packed_nax64[ci] else ff.packed_nax128[ci];
                        const bm: u32 = if (rows <= 64) 64 else 128;
                        enc.setPipeline(pso);
                        enc.setRef(m.weights, 0);
                        enc.setRef(m.s_row, 1);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 4);
                        enc.setValue(FitqDenseParams{ .rows = rows, .n = m.n, .k = m.k, .w = m.w_words, .code_id = m.code_id, .split_k = 1, .unit = m.unit, .rot_out = m.rot_out }, 5);
                        enc.dispatchGroups(.{ .width = m.n / 64, .height = (rows + bm - 1) / bm, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(ff.rht_out_128_bf16);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 0);
                        enc.setRef(m.out_signs orelse dummy, 1);
                        enc.setRef(y, 2);
                        enc.setValue(FitqFastRhtParams{ .rows = rows, .dim = m.n, .has_sign = has_out_sign, .apply_relu2 = r2_flag, .add_res = add_flag, .split_k = 1, .code_id = m.code_id, .unit = m.unit }, 3);
                        enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        return;
                    }
                }
            }
        }

        // Reference scalar fallback (non-M5 or non-standard rot/code shapes)
        const rht_in_blk: u32 = if (m.rot_in > 1) m.rot_in else 1;
        enc.setPipeline(fp.rht_in_bf16);
        enc.setRef(x, 0);
        enc.setRef(m.sign_in orelse dummy, 1);
        enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
        enc.setValue(FitqRhtParams{
            .rows = rows,
            .dim = m.k,
            .block = rht_in_blk,
            .has_sign = if (m.sign_in != null and m.rot_in > 1) 1 else 0,
            .apply_relu2 = 0,
            .add_res = 0,
        }, 3);
        enc.dispatchGroups(.{ .width = m.k / rht_in_blk, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const mm_p = FitqMatmulParams{
            .rows = rows,
            .n = m.n,
            .k = m.k,
            .w = m.w_words,
            .code_id = m.code_id,
            .unit = m.unit,
        };
        if (m.is_plain8) {
            enc.setPipeline(fp.matmul_plain8);
            enc.setRef(m.weights, 0);
            enc.setRef(m.s_row, 1);
            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
            enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
            enc.setValue(mm_p, 4);
            enc.dispatchGroups(.{ .width = (m.n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 32, .height = 4, .depth = 1 });
        } else {
            enc.setPipeline(fp.matmul_packed);
            enc.setRef(m.weights, 0);
            enc.setRef(m.s_row, 1);
            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
            enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
            enc.setValue(mm_p, 4);
            enc.dispatchGroups(.{ .width = m.n / 16, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 16, .height = 4, .depth = 1 });
        }
        enc.barrier();

        const rht_out_blk: u32 = if (m.rot_out > 1) m.rot_out else 1;
        enc.setPipeline(fp.rht_out_bf16);
        enc.setBuffer(self.fitq_y_f32_buf, 0, 0);
        enc.setRef(m.out_signs orelse dummy, 1);
        enc.setRef(y, 2);
        enc.setValue(FitqRhtParams{
            .rows = rows,
            .dim = m.n,
            .block = rht_out_blk,
            .has_sign = if (m.out_signs != null and m.rot_out > 1) 1 else 0,
            .apply_relu2 = if (apply_relu2) 1 else 0,
            .add_res = if (add_residual) 1 else 0,
        }, 3);
        enc.dispatchGroups(.{ .width = if (rht_out_blk > 1) m.n / rht_out_blk else (m.n + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }

    fn dispatchQkOpt(self: *const Model, enc: *mtl.Encoder, x: BufferRef, lw: LinearWeight, sums: BufferRef, y: BufferRef, rows: u32, parts: u32, add_residual: bool) void {
        switch (lw) {
            .qk4 => |w| self.dispatchQk4Opt(enc, x, w, sums, y, rows, parts, add_residual),
            .affine => |m| self.dispatchAffine(enc, x, m, y, m.k, m.n, rows, add_residual),
            .bf16 => |m| self.dispatchBf16(enc, x, m, y, m.k, m.n, rows, add_residual),
            .q8 => |m| self.dispatchQ8(enc, x, m, y, rows, add_residual, false),
            .tfq3 => |m| self.dispatchTfq3(enc, x, m, y, m.k, m.n, rows, add_residual),
            .tfq5 => |m| self.dispatchTfq5(enc, x, m, y, m.orig_k, m.orig_n, rows, add_residual),
            .fitq => |m| self.dispatchFitqLinear(enc, x, m, y, rows, add_residual),
            .concat => |cat| {
                var has_tfq3 = false;
                for (0..cat.count) |i| {
                    if (cat.parts[i] == .tfq3) {
                        has_tfq3 = true;
                        break;
                    }
                }
                if (has_tfq3) self.dispatchTfq3FwhtX(enc, x, cat.k, cat.k, rows);
                for (0..cat.count) |i| {
                    const y_sub = y.at(@as(usize, cat.col_offs[i]) * 2);
                    switch (cat.parts[i]) {
                        .affine => |m| self.dispatchAffine(enc, x, m, y_sub, cat.k, cat.n, rows, add_residual),
                        .bf16 => |m| self.dispatchBf16(enc, x, m, y_sub, cat.k, cat.n, rows, add_residual),
                        .tfq3 => |m| {
                            const used_yr = self.dispatchTfq3Rotated(enc, m, y_sub, cat.n, rows, add_residual);
                            if (used_yr and i + 1 < cat.count) enc.barrier();
                        },
                        .tfq5 => |m| self.dispatchTfq5(enc, x, m, y_sub, cat.k, cat.n, rows, add_residual),
                    }
                }
            },
        }
    }

    fn dispatchQk4Opt(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: QkMatrix, sums: BufferRef, y: BufferRef, rows: u32, parts: u32, add_residual: bool) void {
        if (rows == 1 and use_qmv_1) {
            const tiles = w.tiles();
            const g_cnt = w.groups();
            const params = QkParams{
                .M = 1,
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(g_cnt),
                .first_row = 0,
                .sums_stride = @intCast(self.sums_stride),
                .tile_first = if (add_residual) 1 else 0,
            };
            // 100% contiguous 32-col 128-bit uint4 streaming with empirically optimal K-splitting:
            //   - Wide projections (>=1024 tiles or >=256 tiles & G>=32: lm_head, 2B/27B/30B in_proj): SK=1 zero-barrier
            //   - Narrow projections (<=64 tiles, G>=32: 0.8B/1.5B/2B out_proj/o_proj/down_proj): SK=8 (256..512 SGs!)
            //   - All other projections (0.8B in_proj_all G=16, 1.5B qkv/o, 7B/27B): SK=4 (192..1028 SGs!)
            const is_sk1 = (tiles >= 1024) or (tiles >= 256 and g_cnt >= 32);
            const is_sk8 = (tiles <= 64 and g_cnt >= 32);
            const pso: Pipeline = if (is_sk1)
                self.p.qmv_1
            else if (is_sk8)
                self.p.qmv_1_8col
            else
                self.p.qmv_1_narrow;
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
        const n_parts = @max(1, parts);

        if (self.p.has_tensor_ops) {
            // 2D L2-cached dispatch: grp.x = m_tile (inner), grp.y = n_tile (outer).
            // All M-tiles for each 32-col weight tile launch simultaneously and share the same weights in L2/SLC!
            const pso: Pipeline = if (rows <= 16)
                self.p.qk_16.?
            else if (rows <= 32)
                self.p.qk_32.?
            else if (rows <= 48)
                self.p.qk_48.?
            else
                self.p.qk_32.?;
            const m_tiles: u32 = if (rows <= 48) 1 else (rows + 31) / 32;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);

            var part: u32 = 0;
            while (part < n_parts) : (part += 1) {
                const t0 = total_tiles * part / n_parts;
                const t1 = total_tiles * (part + 1) / n_parts;
                if (t1 <= t0) continue;
                const params = QkParams{
                    .M = @intCast(rows),
                    .K = @intCast(w.k),
                    .N = @intCast(w.n),
                    .G = @intCast(w.groups()),
                    .first_row = 0,
                    .sums_stride = @intCast(self.sums_stride),
                    .tile_first = t0,
                };
                enc.setValue(params, 4);
                enc.dispatchGroups(.{ .width = m_tiles, .height = t1 - t0, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            return;
        }

        var first_row: u32 = 0;
        while (first_row < rows) {
            const rem = rows - first_row;
            const step_rows: u32 = @min(rem, 16);
            const pso: Pipeline = if (step_rows <= 8) self.p.qmm_simd_8 else self.p.qmm_simd_16;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);

            var part: u32 = 0;
            while (part < n_parts) : (part += 1) {
                const t0 = total_tiles * part / n_parts;
                const t1 = total_tiles * (part + 1) / n_parts;
                if (t1 <= t0) continue;
                const params = QkParams{
                    .M = @intCast(step_rows),
                    .K = @intCast(w.k),
                    .N = @intCast(w.n),
                    .G = @intCast(w.groups()),
                    .first_row = @intCast(first_row),
                    .sums_stride = @intCast(self.sums_stride),
                    .tile_first = t0,
                };
                enc.setValue(params, 4);
                enc.dispatchGroups(.{ .width = t1 - t0, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            first_row += step_rows;
        }
    }

    fn dispatchRmsNorm1(self: *const Model, enc: *mtl.Encoder, x: BufferRef, weight: BufferRef, out: BufferRef) void {
        const use_sg = (self.c.hidden_size <= 1024);
        enc.setPipeline(if (use_sg) self.p.rms_norm_1_sg else self.p.rms_norm_1_wide);
        enc.setRef(x, 0);
        enc.setRef(weight, 1);
        enc.setRef(out, 2);
        enc.setValue(NormParams{
            .rows = 1,
            .hidden = @intCast(self.c.hidden_size),
            .sums_stride = 0,
            .eps = self.c.rms_eps,
        }, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = if (use_sg) 32 else 128, .height = 1, .depth = 1 });
    }

    pub fn forwardCommitChain(self: *Model, tokens: []const u32, want_logits: bool, need_full_logits: bool) !u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_rows) return error.BatchTooLarge;
        const rows: u32 = @intCast(tokens.len);
        if (@as(usize, self.pos) + rows > self.max_context) return error.ContextLengthExceeded;

        const t_start = nowMs();

        const tok_dst = self.tokens_buf.slice(u32, rows);
        const pos_dst = self.positions_buf.slice(u32, rows);
        const slot_dst = self.kv_slots_buf.slice(u32, rows);
        const seq_dst = self.seq_lens_buf.slice(u32, rows);
        const win_dst = self.conv_windows_buf.slice([4]u32, rows);
        const step_dst = self.scan_steps_buf.slice(u32, rows);

        for (0..rows) |r| {
            const ur: u32 = @intCast(r);
            tok_dst[r] = tokens[r];
            pos_dst[r] = self.pos + ur;
            slot_dst[r] = self.pos + ur;
            seq_dst[r] = self.pos + ur + 1;
            win_dst[r] = .{ ur, ur + 1, ur + 2, ur + 3 };
            step_dst[r] = ur;
        }

        try self.executeForward(rows, want_logits, true, false, need_full_logits, false, 0, t_start);
        self.pos += rows;
        return if (want_logits) self.out_tok_buf.slice(u32, 1)[0] else 0;
    }

    fn executeForward(
        self: *Model,
        rows: u32,
        want_logits: bool,
        commit_immediately: bool,
        all_row_logits: bool,
        need_full_logits: bool,
        is_tree: bool,
        scan_slots: u32,
        t_start: f64,
    ) !void {
        // Auto-hybrid Metal 4/3 selector:
        // - Metal 4.1 tensor_ops NAX shaders execute on both MTLCommandQueue (metal3_concurrent) and MTL4CommandQueue.
        // - For large (>=64 GiB) / Ergo models, use MTLCommandQueue with concurrent compute encoders (metal3_concurrent):
        //   identical M5 NAX throughput with zero IOGPUCommandDescriptor::prepare residency eviction faults on macOS 26.
        // - Metal 4 command queue for multi-row prefill/verify & >=48-layer GDN decode on smaller models.
        // - Metal 3 serial for minimal launch latency on small-model single-token decode.
        if (std.c.getenv("MLX_TF_API")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "metal3_concurrent")) {
                self.ctx.api = .metal3_concurrent;
            } else if (std.mem.eql(u8, s, "metal3_serial")) {
                self.ctx.api = .metal3_serial;
            } else if (std.mem.eql(u8, s, "metal4_none")) {
                self.ctx.api = .metal4_none;
            } else if (std.mem.eql(u8, s, "metal4_device")) {
                self.ctx.api = .metal4_device;
            }
        } else if (self.auto_api) {
            if (self.c.arch == .ergo or self.w.total_bytes >= 64 * 1024 * 1024 * 1024) {
                self.ctx.api = .metal3_concurrent;
            } else if (self.ctx.has_metal4 and (rows > 1 or (self.c.arch == .qwen35_hybrid and self.c.num_layers >= 48))) {
                self.ctx.api = .metal4_device;
            } else {
                self.ctx.api = .metal3_serial;
            }
        }
        if (self.c.arch == .ergo) {
            return self.executeErgo(rows, want_logits, all_row_logits, is_tree, t_start);
        }
        if (self.c.arch == .nemotron_h) {
            return self.executeNemotronH(rows, want_logits, commit_immediately, all_row_logits, need_full_logits, is_tree, t_start);
        }
        const c = self.c;
        const commit_every: usize = if (self.ctx.isMetal4() and c.num_layers >= 48) 8 else c.num_layers;
        const gdn_qkv_dim: u32 = @intCast(c.gdnQkvDim());
        const gdn_val_dim: u32 = @intCast(c.gdnValDim());
        const gdn_all_stride: u32 = @intCast(c.gdnQkvDim() + c.gdnValDim() + 2 * c.gdn_v_heads);
        const attn_qkv_stride: u32 = @intCast(c.qProjOut() + 2 * c.kvProjOut());

        const use_fused_gdn_1 = (rows == 1 and commit_immediately and use_fused_1 and c.numLinearLayers() > 0 and !self.tape_capture);
        const use_qmv_fused_1 = (rows == 1 and use_qmv_1 and use_fused_1);
        const use_res_fusion = use_qmv_fused_1 and !c.has_post_norms and !c.conv_bias;
        const norm_sums_stride: u32 = if (rows == 1 and use_qmv_1) 0 else self.sums_stride;

        const total_hist: u32 = 3 + rows;
        const hist_src0 = total_hist - 3;
        const hist_src1 = total_hist - 2;
        const hist_src2 = total_hist - 1;

        const scan_pso = if (scan_slots == 0)
            self.p.gdn_scan_1
        else if (scan_slots <= 2)
            self.p.gdn_scan_2
        else if (scan_slots <= 4)
            self.p.gdn_scan_4
        else
            self.p.gdn_scan_8;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // 1. Embedding lookup -> h_buf (+ optional Gemma embed_scale = sqrt(hidden_size))
        self.dispatchEmbed(&enc, self.tokens_buf.view(0), self.h_buf.view(0), rows);
        enc.barrier();
        if (c.embed_scale != 1.0) {
            const cnt: u32 = @intCast(@as(usize, rows) * c.hidden_size);
            enc.setPipeline(self.p.scale_bf16);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setValue(ScaleParams{ .count = cnt, .scale = c.embed_scale }, 1);
            enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }
        if (self.splice_embs_ref) |vref| {
            enc.setPipeline(self.p.splice_vision_embs);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setRef(vref, 1);
            enc.setBuffer(self.splice_idx_buf, 0, 2);
            enc.setValue(SpliceParams{ .rows = rows, .hidden = @intCast(c.hidden_size) }, 3);
            enc.dispatchThreads(.{ .width = c.hidden_size, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        // 2. Layer 0 input_layernorm (+ group sums when rows > 1) -> normed_buf, sums_buf
        if (use_qmv_fused_1) {
            self.dispatchRmsNorm1(&enc, self.h_buf.view(0), self.w.layers[0].input_norm, self.normed_buf.view(0));
        } else {
            enc.setPipeline(self.p.rms_norm_sums);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setRef(self.w.layers[0].input_norm, 1);
            enc.setBuffer(self.normed_buf, 0, 2);
            enc.setBuffer(self.sums_buf, 0, 3);
            enc.setValue(NormParams{
                .rows = rows,
                .hidden = @intCast(c.hidden_size),
                .sums_stride = self.sums_stride,
                .eps = c.rms_eps,
            }, 4);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.barrier();

        var lin_idx: usize = 0;
        var full_idx: usize = 0;
        var lfm_conv_idx: usize = 0;
        var tap_cursor: usize = 0;
        const cur_max_seq: u32 = self.pos + rows;

        for (0..c.num_layers) |li| {
            const lw = self.w.layers[li];

            if (lw.kind == .linear) {
                const state_ref = self.gdn_state_buf.view(lin_idx * self.gdn_state_stride);
                const hist_ref = self.gdn_hist_buf.view(lin_idx * self.gdn_hist_stride);
                const hist_alt_ref = self.gdn_hist_alt_buf.view(lin_idx * self.gdn_hist_stride);
                // When not committing immediately (speculative verify) or capturing tape, each linear layer gets its own slice;
                // when committing immediately without tape capture, reuse slice 0 to stay hot in SLC!
                const vbase = (if (commit_immediately and !self.tape_capture) 0 else lin_idx) * self.gdn_vl.layer_stride;
                const q_ref = self.gdn_verify_buf.view(vbase + self.gdn_vl.q_off);
                const k_ref = self.gdn_verify_buf.view(vbase + self.gdn_vl.k_off);
                const v_ref = self.gdn_verify_buf.view(vbase + self.gdn_vl.v_off);
                const dec_ref = self.gdn_verify_buf.view(vbase + self.gdn_vl.decay_off);
                const mix_ref = self.gdn_verify_buf.view(vbase + self.gdn_vl.mix_off);
                const qkv_save_ref = self.gdn_verify_buf.view(vbase + self.gdn_vl.qkv_off);
                lin_idx += 1;

                self.dispatchQk(&enc, self.normed_buf.view(0), lw.linear.in_proj_all, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                enc.barrier();

                if (use_fused_gdn_1) {
                    const gdn_fp = GdnFusedStepParams{
                        .nk = @intCast(c.gdn_k_heads),
                        .nv = @intCast(c.gdn_v_heads),
                        .qkv_dim = gdn_qkv_dim,
                        .in_proj_stride = gdn_all_stride,
                        .z_offset = gdn_qkv_dim,
                        .b_offset = gdn_qkv_dim + gdn_val_dim,
                        .a_offset = gdn_qkv_dim + gdn_val_dim + @as(u32, @intCast(c.gdn_v_heads)),
                        .sums_stride = self.sums_stride,
                        .write_sums = if (use_qmv_1) 0 else 1,
                        .eps = c.rms_eps,
                    };
                    if (c.gdn_v_heads >= 32) {
                        // Super-fused SRAM-resident GDN step: conv + scan + norm_gate in 1 dispatch!
                        enc.setPipeline(self.p.gdn_fused_step_1.?);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(hist_ref, 1);
                        enc.setRef(hist_alt_ref, 2);
                        enc.setRef(lw.linear.conv_weight, 3);
                        enc.setRef(lw.linear.a_log, 4);
                        enc.setRef(lw.linear.dt_bias, 5);
                        enc.setRef(lw.linear.gdn_norm, 6);
                        enc.setRef(state_ref, 7);
                        enc.setBuffer(self.act_buf, 0, 8);
                        enc.setBuffer(self.sums_buf, 0, 9);
                        enc.setValue(gdn_fp, 10);
                        enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        // High-occupancy 4x-split GDN conv+scan for nv < 32 (64 TGs -> all 40 cores lit up!)
                        enc.setPipeline(self.p.gdn_conv_scan_split_1.?);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(hist_ref, 1);
                        enc.setRef(hist_alt_ref, 2);
                        enc.setRef(lw.linear.conv_weight, 3);
                        enc.setRef(lw.linear.a_log, 4);
                        enc.setRef(lw.linear.dt_bias, 5);
                        enc.setRef(state_ref, 6);
                        enc.setBuffer(self.gdn_scan_out_buf, 0, 7);
                        enc.setValue(gdn_fp, 8);
                        enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(self.p.gdn_norm_gate_sums);
                        enc.setBuffer(self.gdn_scan_out_buf, 0, 0);
                        enc.setBuffer(self.proj_big_buf, 0, 1);
                        enc.setRef(lw.linear.gdn_norm, 2);
                        enc.setBuffer(self.act_buf, 0, 3);
                        enc.setBuffer(self.sums_buf, 0, 4);
                        enc.setValue(GdnNormParams{
                            .rows = 1,
                            .nv = @intCast(c.gdn_v_heads),
                            .dv = @intCast(c.gdn_v_dim),
                            .in_proj_stride = gdn_all_stride,
                            .z_offset = gdn_qkv_dim,
                            .sums_stride = norm_sums_stride,
                            .eps = c.rms_eps,
                        }, 5);
                        enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                } else {
                    enc.setPipeline(self.p.gdn_conv.?);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setRef(hist_ref, 1);
                    enc.setRef(lw.linear.conv_weight, 2);
                    enc.setRef(lw.linear.a_log, 3);
                    enc.setRef(lw.linear.dt_bias, 4);
                    enc.setBuffer(self.conv_windows_buf, 0, 5);
                    enc.setValue(GdnConvParams{
                        .rows = rows,
                        .nk = @intCast(c.gdn_k_heads),
                        .nv = @intCast(c.gdn_v_heads),
                        .qkv_dim = gdn_qkv_dim,
                        .in_proj_stride = gdn_all_stride,
                        .b_offset = gdn_qkv_dim + gdn_val_dim,
                        .a_offset = gdn_qkv_dim + gdn_val_dim + @as(u32, @intCast(c.gdn_v_heads)),
                        .commit_single = if (commit_immediately and rows == 1) 1 else 0,
                        .save_qkv = if (!commit_immediately or self.tape_capture) 1 else 0,
                    }, 6);
                    enc.setRef(q_ref, 7);
                    enc.setRef(k_ref, 8);
                    enc.setRef(v_ref, 9);
                    enc.setRef(dec_ref, 10);
                    enc.setRef(mix_ref, 11);
                    enc.setRef(qkv_save_ref, 12);
                    enc.dispatchGroups(.{ .width = 1, .height = 2 * c.gdn_k_heads + c.gdn_v_heads, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();

                    if (self.tape_capture and scan_slots == 0) {
                        const corr_ref = self.gdn_verify_buf.view(vbase + self.gdn_vl.corr_off);
                        enc.setPipeline(self.p.gdn_scan_record_corr.?);
                        enc.setRef(q_ref, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setRef(dec_ref, 3);
                        enc.setRef(mix_ref, 4);
                        enc.setRef(state_ref, 5);
                        enc.setBuffer(self.scan_steps_buf, 0, 6);
                        enc.setValue(GdnScanParams{
                            .rows = rows,
                            .nk = @intCast(c.gdn_k_heads),
                            .nv = @intCast(c.gdn_v_heads),
                            .commit_state = if (commit_immediately) 1 else 0,
                        }, 7);
                        enc.setBuffer(self.gdn_scan_out_buf, 0, 8);
                        enc.setRef(corr_ref, 9);
                        enc.dispatchGroups(.{ .width = 1, .height = c.gdn_v_dim / 4, .depth = c.gdn_v_heads }, .{ .width = 32, .height = 1, .depth = 1 });
                    } else {
                        enc.setPipeline(scan_pso.?);
                        enc.setRef(q_ref, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setRef(dec_ref, 3);
                        enc.setRef(mix_ref, 4);
                        enc.setRef(state_ref, 5);
                        enc.setBuffer(self.scan_steps_buf, 0, 6);
                        enc.setValue(GdnScanParams{
                            .rows = rows,
                            .nk = @intCast(c.gdn_k_heads),
                            .nv = @intCast(c.gdn_v_heads),
                            .commit_state = if (commit_immediately) 1 else 0,
                        }, 7);
                        enc.setBuffer(self.gdn_scan_out_buf, 0, 8);
                        enc.dispatchGroups(.{ .width = 1, .height = c.gdn_v_dim / 4, .depth = c.gdn_v_heads }, .{ .width = 32, .height = 1, .depth = 1 });
                    }

                    if (commit_immediately and rows > 1) {
                        enc.setPipeline(self.p.gdn_commit_history.?);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(hist_ref, 1);
                        enc.setValue(GdnHistCommitParams{
                            .qkv_dim = gdn_qkv_dim,
                            .in_proj_stride = gdn_all_stride,
                            .src0 = hist_src0,
                            .src1 = hist_src1,
                            .src2 = hist_src2,
                        }, 2);
                        enc.dispatchThreads(.{ .width = gdn_qkv_dim / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    }
                    enc.barrier();

                    enc.setPipeline(self.p.gdn_norm_gate_sums);
                    enc.setBuffer(self.gdn_scan_out_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setRef(lw.linear.gdn_norm, 2);
                    enc.setBuffer(self.act_buf, 0, 3);
                    enc.setBuffer(self.sums_buf, 0, 4);
                    enc.setValue(GdnNormParams{
                        .rows = rows,
                        .nv = @intCast(c.gdn_v_heads),
                        .dv = @intCast(c.gdn_v_dim),
                        .in_proj_stride = gdn_all_stride,
                        .z_offset = gdn_qkv_dim,
                        .sums_stride = self.sums_stride,
                        .eps = c.rms_eps,
                    }, 5);
                    enc.dispatchGroups(.{ .width = c.gdn_v_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();
                }

                if (use_qmv_fused_1) {
                    self.dispatchQkOpt(&enc, self.act_buf.view(0), lw.linear.out_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
                } else {
                    self.dispatchQk(&enc, self.act_buf.view(0), lw.linear.out_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                }
                enc.barrier();
            } else if (lw.kind == .short_conv) {
                const sc = lw.short_conv;
                const hist_ref = self.lfm_hist_buf.view(lfm_conv_idx * self.lfm_hist_stride);
                lfm_conv_idx += 1;

                self.dispatchQk(&enc, self.normed_buf.view(0), sc.in_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                enc.barrier();

                enc.setPipeline(self.p.lfm2_short_conv_sums);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setRef(sc.in_bias orelse self.w.final_norm, 1);
                enc.setRef(sc.conv_weight, 2);
                enc.setRef(sc.conv_bias orelse self.w.final_norm, 3);
                enc.setRef(hist_ref, 4);
                enc.setBuffer(self.act_buf, 0, 5);
                enc.setBuffer(self.sums_buf, 0, 6);
                enc.setValue(LfmConvParams{
                    .rows = rows,
                    .hidden = @intCast(c.hidden_size),
                    .l_cache = @intCast(c.conv_l_cache),
                    .sums_stride = self.sums_stride,
                    .has_in_bias = if (sc.in_bias != null) 1 else 0,
                    .has_conv_bias = if (sc.conv_bias != null) 1 else 0,
                    .commit_hist = if (commit_immediately) 1 else 0,
                }, 7);
                enc.dispatchGroups(.{ .width = c.hidden_size / 64, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                if (use_res_fusion and sc.out_bias == null) {
                    self.dispatchQkOpt(&enc, self.act_buf.view(0), sc.out_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
                } else {
                    self.dispatchQk(&enc, self.act_buf.view(0), sc.out_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                    if (sc.out_bias) |ob| {
                        enc.barrier();
                        enc.setPipeline(self.p.add_bias_bf16);
                        enc.setBuffer(self.delta_buf, 0, 0);
                        enc.setRef(ob, 1);
                        enc.setValue(AddBiasParams{ .rows = rows, .cols = @intCast(c.hidden_size) }, 2);
                        enc.dispatchThreads(.{ .width = c.hidden_size, .height = rows, .depth = 1 }, .{ .width = 16, .height = 16, .depth = 1 });
                    }
                    if (use_res_fusion and sc.out_bias != null) {
                        // Fall through cleanly: we must add delta_buf to h_buf if use_res_fusion expects h_buf updated!
                        // Handled below by forcing add_rms_norm_sums when sc.out_bias != null.
                    }
                }
                enc.barrier();
            } else if (c.use_mla) {
                const k_ref = self.k_cache_buf.view(full_idx * self.kv_layer_stride);
                const v_ref = self.v_cache_buf.view(full_idx * self.kv_layer_stride);
                full_idx += 1;
                const ml = lw.mla;

                // 1. Project x -> kv_a (and q_a or direct q_proj) while sums_buf still holds normed_buf sums
                self.dispatchQk(&enc, self.normed_buf.view(0), ml.kv_a_proj, self.sums_buf.view(0), self.mla_kv_a_buf.view(0), rows, 1);
                enc.barrier();
                if (ml.has_q_lora) {
                    self.dispatchQk(&enc, self.normed_buf.view(0), ml.q_a_proj, self.sums_buf.view(0), self.mla_q_raw_buf.view(0), rows, 1);
                } else {
                    self.dispatchQk(&enc, self.normed_buf.view(0), ml.q_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                }
                enc.barrier();

                // 2. Q path: optional q_a_layernorm -> q_b_proj -> RoPE on q_pe into attn_q_buf
                if (ml.has_q_lora) {
                    enc.setPipeline(self.p.mla_rms_norm_sums);
                    enc.setBuffer(self.mla_q_raw_buf, 0, 0);
                    enc.setRef(ml.q_a_bias orelse self.w.final_norm, 1);
                    enc.setRef(ml.q_a_norm, 2);
                    enc.setBuffer(self.mla_q_norm_buf, 0, 3);
                    enc.setBuffer(self.sums_buf, 0, 4);
                    enc.setValue(MlaNormParams{
                        .rows = rows,
                        .dim = @intCast(c.q_lora_rank),
                        .sums_stride = self.sums_stride,
                        .has_bias = if (ml.q_a_bias != null) 1 else 0,
                        .eps = c.rms_eps,
                    }, 5);
                    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    self.dispatchQk(&enc, self.mla_q_norm_buf.view(0), ml.q_b_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                    enc.barrier();
                }

                enc.setPipeline(self.p.mla_q_rope);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setBuffer(self.inv_freq_buf, 0, 1);
                enc.setBuffer(self.positions_buf, 0, 2);
                enc.setBuffer(self.attn_q_buf, 0, 3);
                enc.setValue(MlaQPrepParams{
                    .rows = rows,
                    .num_heads = @intCast(c.num_heads),
                    .qk_nope_dim = @intCast(c.qk_nope_head_dim),
                    .qk_rope_dim = @intCast(c.qk_rope_head_dim),
                    .rope_interleaved = if (c.rope_interleaved) 1 else 0,
                    .rope_mscale = c.rope_mscale,
                }, 4);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

                // 3. KV path: RMSNorm(kv_latent) + RoPE(k_pe) -> kv_b_proj -> scatter into K/V cache
                enc.setPipeline(self.p.mla_kv_a_norm_rope);
                enc.setBuffer(self.mla_kv_a_buf, 0, 0);
                enc.setRef(ml.kv_a_bias orelse self.w.final_norm, 1);
                enc.setRef(ml.kv_a_norm, 2);
                enc.setBuffer(self.inv_freq_buf, 0, 3);
                enc.setBuffer(self.positions_buf, 0, 4);
                enc.setBuffer(self.mla_kv_lat_buf, 0, 5);
                enc.setBuffer(self.mla_kpe_buf, 0, 6);
                enc.setBuffer(self.sums_buf, 0, 7);
                enc.setValue(MlaKvAParams{
                    .rows = rows,
                    .kv_lora_rank = @intCast(c.kv_lora_rank),
                    .qk_rope_dim = @intCast(c.qk_rope_head_dim),
                    .sums_stride = self.sums_stride,
                    .has_bias = if (ml.kv_a_bias != null) 1 else 0,
                    .rope_interleaved = if (c.rope_interleaved) 1 else 0,
                    .eps = c.rms_eps,
                    .rope_mscale = c.rope_mscale,
                }, 8);
                enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                self.dispatchQk(&enc, self.mla_kv_lat_buf.view(0), ml.kv_b_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                enc.barrier();

                const kv_row_stride: u32 = @intCast(c.maxKvWidth());
                enc.setPipeline(self.p.mla_kv_b_scatter);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setBuffer(self.mla_kpe_buf, 0, 1);
                enc.setBuffer(self.kv_slots_buf, 0, 2);
                enc.setRef(k_ref, 3);
                enc.setRef(v_ref, 4);
                enc.setValue(MlaScatterParams{
                    .rows = rows,
                    .num_heads = @intCast(c.num_heads),
                    .qk_nope_dim = @intCast(c.qk_nope_head_dim),
                    .qk_rope_dim = @intCast(c.qk_rope_head_dim),
                    .v_dim = @intCast(c.v_head_dim),
                    .kv_row_stride = kv_row_stride,
                }, 5);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                // 4. MLA FlashAttention (distinct qk_dim and v_dim) + o_proj
                enc.setPipeline(self.p.mla_flash_attn);
                enc.setBuffer(self.attn_q_buf, 0, 0);
                enc.setRef(k_ref, 1);
                enc.setRef(v_ref, 2);
                enc.setBuffer(self.seq_lens_buf, 0, 3);
                enc.setBuffer(self.tree_masks_buf, 0, 4);
                enc.setBuffer(self.act_buf, 0, 5);
                enc.setBuffer(self.sums_buf, 0, 6);
                enc.setValue(MlaFlashParams{
                    .rows = rows,
                    .num_heads = @intCast(c.num_heads),
                    .qk_dim = @intCast(c.mlaQHeadDim()),
                    .v_dim = @intCast(c.v_head_dim),
                    .kv_row_stride = kv_row_stride,
                    .sums_stride = self.sums_stride,
                    .base_pos = self.pos,
                    .is_tree = if (is_tree) 1 else 0,
                    .scale = c.mla_attn_scale,
                }, 7);
                enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();

                if (use_res_fusion) {
                    self.dispatchQkOpt(&enc, self.act_buf.view(0), ml.o_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
                } else {
                    self.dispatchQk(&enc, self.act_buf.view(0), ml.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                }
                enc.barrier();
            } else {
                const k_ref = self.k_cache_buf.view(full_idx * self.kv_layer_stride);
                const v_ref = self.v_cache_buf.view(full_idx * self.kv_layer_stride);
                full_idx += 1;

                self.dispatchQk(&enc, self.normed_buf.view(0), lw.full.qkv_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                enc.barrier();

                const l_hd = c.layerHeadDim(li);
                const l_kv = c.layerKvHeads(li);
                const l_sw: u32 = if (c.layer_is_sliding[li]) @intCast(c.sliding_window) else 0;
                const l_qkv_stride: u32 = @intCast(c.layerQkvStride(li));
                const l_k_eq_v = c.layer_k_eq_v[li];
                const l_rope_dims: u32 = if (c.is_gemma4) @intCast(l_hd) else @intCast(c.rope_dims);
                const l_inv_freq = if (c.has_dual_rope and c.layer_is_sliding[li]) self.inv_freq_local_buf else self.inv_freq_buf;
                const scale: f32 = if (c.is_gemma4)
                    1.0
                else if (c.query_pre_attn_scalar > 0.0)
                    1.0 / @sqrt(c.query_pre_attn_scalar)
                else
                    1.0 / @sqrt(@as(f32, @floatFromInt(l_hd)));

                if (c.arch == .qwen2_dense and l_hd == 128 and c.rope_dims == 128 and c.attn_softcap == 0.0 and !c.has_v_norm and !l_k_eq_v and !c.has_dual_rope and !c.is_gemma and !c.rope_interleaved) {
                    const bias_ref = lw.full.qkv_bias orelse self.w.final_norm;
                    if (rows == 1 and commit_immediately and use_qmv_fused_1 and !is_tree) {
                        // Super-fused Bias + optional Q/K norm + RoPE + KV-store + Flash GQA in ONE dispatch!
                        enc.setPipeline(self.p.attn_std128_decode_1);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(bias_ref, 1);
                        enc.setBuffer(l_inv_freq, 0, 2);
                        enc.setRef(k_ref, 3);
                        enc.setRef(v_ref, 4);
                        enc.setBuffer(self.act_buf, 0, 5);
                        enc.setValue(Std128Decode1Params{
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(l_kv),
                            .qkv_stride = l_qkv_stride,
                            .has_bias = if (lw.full.qkv_bias != null) 1 else 0,
                            .use_rope = if (c.use_rope) 1 else 0,
                            .pos = self.pos,
                            .scale = scale,
                            .has_qk_norm = if (c.has_qk_norm) 1 else 0,
                            .sliding_window = l_sw,
                            .eps = c.rms_eps,
                        }, 6);
                        enc.setRef(lw.full.q_norm, 7);
                        enc.setRef(lw.full.k_norm, 8);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(self.p.attn_std128_rope_store);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(bias_ref, 1);
                        enc.setBuffer(l_inv_freq, 0, 2);
                        enc.setBuffer(self.positions_buf, 0, 3);
                        enc.setBuffer(self.kv_slots_buf, 0, 4);
                        enc.setBuffer(self.attn_q_buf, 0, 5);
                        enc.setRef(k_ref, 6);
                        enc.setRef(v_ref, 7);
                        enc.setValue(Std128PrepParams{
                            .rows = rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(l_kv),
                            .qkv_stride = l_qkv_stride,
                            .has_bias = if (lw.full.qkv_bias != null) 1 else 0,
                            .use_rope = if (c.use_rope) 1 else 0,
                            .has_qk_norm = if (c.has_qk_norm) 1 else 0,
                            .eps = c.rms_eps,
                        }, 8);
                        enc.setRef(lw.full.q_norm, 9);
                        enc.setRef(lw.full.k_norm, 10);
                        enc.dispatchGroups(.{ .width = c.num_heads + l_kv, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        const fp = AttnFlashParams{
                            .rows = rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(l_kv),
                            .qkv_stride = l_qkv_stride,
                            .sums_stride = norm_sums_stride,
                            .scale = scale,
                            .splits = 1,
                            .base_pos = self.pos,
                            .is_tree = if (is_tree) 1 else 0,
                            .sliding_window = l_sw,
                            .softcap = c.attn_softcap,
                        };
                        enc.setPipeline(self.p.attn_std128_flash);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setBuffer(self.seq_lens_buf, 0, 3);
                        enc.setBuffer(self.tree_masks_buf, 0, 4);
                        enc.setBuffer(self.act_buf, 0, 5);
                        enc.setBuffer(self.sums_buf, 0, 6);
                        enc.setValue(fp, 7);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                } else if (c.arch == .qwen2_dense or !c.attn_output_gate) {
                    // Universal general-HD path (HD = 64..512; optional Q/K/V norm, k_eq_v, bias, dual RoPE, sliding_window, softcap)
                    const bias_ref = lw.full.qkv_bias orelse self.w.final_norm;
                    enc.setPipeline(self.p.attn_gen_rope_store);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setRef(bias_ref, 1);
                    enc.setRef(lw.full.q_norm, 2);
                    enc.setRef(lw.full.k_norm, 3);
                    enc.setBuffer(l_inv_freq, 0, 4);
                    enc.setBuffer(self.positions_buf, 0, 5);
                    enc.setBuffer(self.kv_slots_buf, 0, 6);
                    enc.setBuffer(self.attn_q_buf, 0, 7);
                    enc.setRef(k_ref, 8);
                    enc.setRef(v_ref, 9);
                    enc.setValue(GenPrepParams{
                        .rows = rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(l_kv),
                        .head_dim = @intCast(l_hd),
                        .rope_dims = l_rope_dims,
                        .qkv_stride = l_qkv_stride,
                        .has_bias = if (lw.full.qkv_bias != null) 1 else 0,
                        .has_qk_norm = if (c.has_qk_norm) 1 else 0,
                        .use_rope = if (c.use_rope) 1 else 0,
                        .has_v_norm = if (c.has_v_norm) 1 else 0,
                        .k_eq_v = if (l_k_eq_v) 1 else 0,
                        .rope_interleaved = if (c.rope_interleaved) 1 else 0,
                        .eps = c.rms_eps,
                    }, 10);
                    enc.dispatchGroups(.{ .width = c.num_heads + l_kv, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(self.p.attn_gen_flash);
                    enc.setBuffer(self.attn_q_buf, 0, 0);
                    enc.setRef(k_ref, 1);
                    enc.setRef(v_ref, 2);
                    enc.setBuffer(self.seq_lens_buf, 0, 3);
                    enc.setBuffer(self.tree_masks_buf, 0, 4);
                    enc.setBuffer(self.act_buf, 0, 5);
                    enc.setBuffer(self.sums_buf, 0, 6);
                    enc.setValue(GenFlashParams{
                        .rows = rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(l_kv),
                        .head_dim = @intCast(l_hd),
                        .sums_stride = norm_sums_stride,
                        .base_pos = self.pos,
                        .is_tree = if (is_tree) 1 else 0,
                        .sliding_window = l_sw,
                        .scale = scale,
                        .softcap = c.attn_softcap,
                    }, 7);
                    enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                } else {
                    if (rows == 1 and commit_immediately and use_qmv_fused_1 and !is_tree and (!use_split_k or cur_max_seq <= 256)) {
                        // Super-fused Q/K norm + partial RoPE + KV-store + Flash GQA + sigmoid(gate) in ONE dispatch!
                        enc.setPipeline(self.p.attn_qwen35_decode_1);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(lw.full.q_norm, 1);
                        enc.setRef(lw.full.k_norm, 2);
                        enc.setBuffer(self.inv_freq_buf, 0, 3);
                        enc.setRef(k_ref, 4);
                        enc.setRef(v_ref, 5);
                        enc.setBuffer(self.act_buf, 0, 6);
                        enc.setValue(Qwen35Decode1Params{
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .qkv_stride = attn_qkv_stride,
                            .pos = self.pos,
                            .eps = c.rms_eps,
                            .scale = scale,
                        }, 7);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(self.p.attn_qk_rope_store);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(lw.full.q_norm, 1);
                        enc.setRef(lw.full.k_norm, 2);
                        enc.setBuffer(self.inv_freq_buf, 0, 3);
                        enc.setBuffer(self.positions_buf, 0, 4);
                        enc.setBuffer(self.kv_slots_buf, 0, 5);
                        enc.setBuffer(self.attn_q_buf, 0, 6);
                        enc.setRef(k_ref, 7);
                        enc.setRef(v_ref, 8);
                        enc.setValue(AttnPrepParams{
                            .rows = rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .qkv_stride = attn_qkv_stride,
                            .eps = c.rms_eps,
                        }, 9);
                        enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        if (rows == 1 and use_split_k and cur_max_seq > 256 and !is_tree) {
                            const splits: u32 = @min(max_splits, @max(4, (cur_max_seq + 63) / 64));
                            const fp = AttnFlashParams{
                                .rows = rows,
                                .num_heads = @intCast(c.num_heads),
                                .num_kv_heads = @intCast(c.num_kv_heads),
                                .qkv_stride = attn_qkv_stride,
                                .sums_stride = self.sums_stride,
                                .scale = scale,
                                .splits = splits,
                                .base_pos = self.pos,
                                .is_tree = 0,
                            };
                            enc.setPipeline(self.p.attn_flash_split);
                            enc.setBuffer(self.attn_q_buf, 0, 0);
                            enc.setRef(k_ref, 1);
                            enc.setRef(v_ref, 2);
                            enc.setBuffer(self.seq_lens_buf, 0, 3);
                            enc.setBuffer(self.partial_acc_buf, 0, 4);
                            enc.setBuffer(self.partial_ml_buf, 0, 5);
                            enc.setValue(fp, 6);
                            enc.dispatchGroups(.{ .width = splits, .height = c.num_heads, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();

                            enc.setPipeline(self.p.attn_merge_gate_sums);
                            enc.setBuffer(self.partial_acc_buf, 0, 0);
                            enc.setBuffer(self.partial_ml_buf, 0, 1);
                            enc.setBuffer(self.proj_big_buf, 0, 2);
                            enc.setBuffer(self.act_buf, 0, 3);
                            enc.setBuffer(self.sums_buf, 0, 4);
                            enc.setValue(fp, 5);
                            enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            enc.barrier();
                        } else {
                            enc.setPipeline(self.p.attn_flash_fused);
                            enc.setBuffer(self.attn_q_buf, 0, 0);
                            enc.setBuffer(self.proj_big_buf, 0, 1);
                            enc.setRef(k_ref, 2);
                            enc.setRef(v_ref, 3);
                            enc.setBuffer(self.seq_lens_buf, 0, 4);
                            enc.setBuffer(self.tree_masks_buf, 0, 5);
                            enc.setBuffer(self.act_buf, 0, 6);
                            enc.setBuffer(self.sums_buf, 0, 7);
                            enc.setValue(AttnFlashParams{
                                .rows = rows,
                                .num_heads = @intCast(c.num_heads),
                                .num_kv_heads = @intCast(c.num_kv_heads),
                                .qkv_stride = attn_qkv_stride,
                                .sums_stride = self.sums_stride,
                                .scale = scale,
                                .splits = 1,
                                .base_pos = self.pos,
                                .is_tree = if (is_tree) 1 else 0,
                            }, 8);
                            enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    }
                }

                if (use_res_fusion) {
                    self.dispatchQkOpt(&enc, self.act_buf.view(0), lw.full.o_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
                } else {
                    self.dispatchQk(&enc, self.act_buf.view(0), lw.full.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                }
                enc.barrier();
            }

            // Post-attention residual + norm (+ sums on multi-row)
            if (c.has_post_norms) {
                enc.setPipeline(self.p.norm_res_norm_sums);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(self.delta_buf, 0, 1);
                enc.setRef(lw.post_attn_norm, 2);
                enc.setRef(lw.layer_scalar, 3);
                enc.setRef(lw.pre_ff_norm, 4);
                enc.setBuffer(self.normed_buf, 0, 5);
                enc.setBuffer(self.sums_buf, 0, 6);
                enc.setValue(PostNormResParams{
                    .rows = rows,
                    .hidden = @intCast(c.hidden_size),
                    .sums_stride = norm_sums_stride,
                    .has_scalar = 0,
                    .eps = c.rms_eps,
                }, 7);
                enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else if (use_res_fusion) {
                self.dispatchRmsNorm1(&enc, self.h_buf.view(0), lw.post_attn_norm, self.normed_buf.view(0));
            } else {
                enc.setPipeline(self.p.add_rms_norm_sums);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(self.delta_buf, 0, 1);
                enc.setRef(lw.post_attn_norm, 2);
                enc.setBuffer(self.normed_buf, 0, 3);
                enc.setBuffer(self.sums_buf, 0, 4);
                enc.setValue(NormParams{
                    .rows = rows,
                    .hidden = @intCast(c.hidden_size),
                    .sums_stride = norm_sums_stride,
                    .eps = c.rms_eps,
                }, 5);
                enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            enc.barrier();

            // MLP (Dense SwiGLU OR Sparse SwiGLU MoE + optional gated shared expert)
            if (lw.is_moe) {
                const mw = lw.swiglu_moe;
                // 1. Router logits -> softmax top-K selection
                enc.setPipeline(self.p.moe_gate_logits.?);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setRef(mw.gate_weight, 1);
                enc.setBuffer(self.moe_logits_buf, 0, 2);
                enc.setValue(GateParams{
                    .rows = rows,
                    .hidden = @intCast(c.hidden_size),
                    .n_experts = @intCast(c.n_routed_experts),
                }, 3);
                enc.dispatchGroups(.{ .width = (c.n_routed_experts + 3) / 4, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.moe_topk_select.?);
                enc.setBuffer(self.moe_logits_buf, 0, 0);
                enc.setRef(mw.gate_bias orelse self.w.final_norm, 1);
                enc.setBuffer(self.moe_inds_buf, 0, 2);
                enc.setBuffer(self.moe_weights_buf, 0, 3);
                enc.setValue(TopkParams{
                    .rows = rows,
                    .n_experts = @intCast(c.n_routed_experts),
                    .top_k = @intCast(c.num_experts_per_tok),
                    .norm_topk_prob = if (c.norm_topk_prob) 1 else 0,
                    .routed_scaling_factor = c.routed_scaling_factor,
                    .use_softmax = if (c.moe_use_sigmoid) 0 else 1,
                    .has_e_bias = if (mw.gate_bias != null) 1 else 0,
                    .n_group = @intCast(c.n_group),
                    .topk_group = @intCast(c.topk_group),
                }, 4);
                enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();

                // 2. Top-K routed SwiGLU experts (gate+up -> silu(gate)*up -> down)
                const gu_p = MoeSwigluParams{
                    .rows = rows,
                    .top_k = @intCast(c.num_experts_per_tok),
                    .K = @intCast(c.hidden_size),
                    .N = @intCast(c.moe_intermediate_size),
                    .bits = mw.bits,
                    .gs = mw.gs,
                    .sb_dtype = @backingInt(mw.sb_dtype),
                    .x_per_expert = 0,
                    .code_stride = mw.gu_code_stride,
                    .sb_stride = mw.gu_sb_stride,
                };
                const dn_p = MoeSwigluParams{
                    .rows = rows,
                    .top_k = @intCast(c.num_experts_per_tok),
                    .K = @intCast(c.moe_intermediate_size),
                    .N = @intCast(c.hidden_size),
                    .bits = mw.bits,
                    .gs = mw.gs,
                    .sb_dtype = @backingInt(mw.sb_dtype),
                    .x_per_expert = 1,
                    .code_stride = mw.dn_code_stride,
                    .sb_stride = mw.dn_sb_stride,
                };
                switch (mw.storage) {
                    .qk4 => {
                        enc.setPipeline(self.p.moe_swiglu_gu_qk4.?);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(mw.gate_codes, 1);
                        enc.setRef(mw.up_codes, 2);
                        enc.setBuffer(self.moe_inds_buf, 0, 3);
                        enc.setBuffer(self.moe_act_buf, 0, 4);
                        enc.setValue(gu_p, 5);
                        enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(self.p.moe_expert_qmv.?);
                        enc.setBuffer(self.moe_act_buf, 0, 0);
                        enc.setRef(mw.down_codes, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_out_buf, 0, 3);
                        enc.setValue(MoeExpertParams{
                            .rows = rows,
                            .top_k = @intCast(c.num_experts_per_tok),
                            .K = @intCast(c.moe_intermediate_size),
                            .N = @intCast(c.hidden_size),
                            .G = @intCast(c.moe_intermediate_size / 64),
                            .apply_relu2 = 0,
                            .x_per_expert = 1,
                            .expert_stride = mw.dn_code_stride,
                        }, 4);
                        enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    },
                    .affine => {
                        enc.setPipeline(self.p.moe_swiglu_gu_affine.?);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(mw.gate_codes, 1);
                        enc.setRef(mw.gate_scales, 2);
                        enc.setRef(mw.gate_biases, 3);
                        enc.setRef(mw.up_codes, 4);
                        enc.setRef(mw.up_scales, 5);
                        enc.setRef(mw.up_biases, 6);
                        enc.setBuffer(self.moe_inds_buf, 0, 7);
                        enc.setBuffer(self.moe_act_buf, 0, 8);
                        enc.setValue(gu_p, 9);
                        enc.dispatchGroups(.{ .width = (c.moe_intermediate_size + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(self.p.moe_swiglu_dn_affine.?);
                        enc.setBuffer(self.moe_act_buf, 0, 0);
                        enc.setRef(mw.down_codes, 1);
                        enc.setRef(mw.down_scales, 2);
                        enc.setRef(mw.down_biases, 3);
                        enc.setBuffer(self.moe_inds_buf, 0, 4);
                        enc.setBuffer(self.moe_out_buf, 0, 5);
                        enc.setValue(dn_p, 6);
                        enc.dispatchGroups(.{ .width = (c.hidden_size + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    },
                    .bf16 => {
                        enc.setPipeline(self.p.moe_swiglu_gu_bf16.?);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(mw.gate_codes, 1);
                        enc.setRef(mw.up_codes, 2);
                        enc.setBuffer(self.moe_inds_buf, 0, 3);
                        enc.setBuffer(self.moe_act_buf, 0, 4);
                        enc.setValue(gu_p, 5);
                        enc.dispatchGroups(.{ .width = (c.moe_intermediate_size + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(self.p.moe_swiglu_dn_bf16.?);
                        enc.setBuffer(self.moe_act_buf, 0, 0);
                        enc.setRef(mw.down_codes, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_out_buf, 0, 3);
                        enc.setValue(dn_p, 4);
                        enc.dispatchGroups(.{ .width = (c.hidden_size + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    },
                }

                // 3. Optional SwiGLU shared expert (+ optional Qwen3.5 scalar sigmoid gate)
                if (mw.has_shared) {
                    const sh_inter: u32 = mw.shared_gate_up.rowsOut() / 2;
                    self.dispatchQk(&enc, self.normed_buf.view(0), mw.shared_gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.gu_activate_sums);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setBuffer(self.act_buf, 0, 1);
                    enc.setBuffer(self.sums_buf, 0, 2);
                    enc.setValue(MlpActParams{
                        .rows = rows,
                        .inter = sh_inter,
                        .sums_stride = self.sums_stride,
                    }, 3);
                    enc.dispatchGroups(.{ .width = sh_inter / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();

                    self.dispatchQk(&enc, self.act_buf.view(0), mw.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), rows, 1);
                    if (mw.shared_gate_vec) |sgv| {
                        enc.setPipeline(self.p.moe_shared_gate_scalar.?);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(sgv, 1);
                        enc.setBuffer(self.moe_shared_gate_buf, 0, 2);
                        enc.setValue(GateParams{
                            .rows = rows,
                            .hidden = @intCast(c.hidden_size),
                            .n_experts = 1,
                        }, 3);
                        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    }
                    enc.barrier();
                }

                // 4. Weighted expert combine (+ shared expert + optional residual add)
                enc.setPipeline(self.p.moe_combine_swiglu.?);
                enc.setBuffer(self.moe_out_buf, 0, 0);
                enc.setBuffer(self.moe_weights_buf, 0, 1);
                enc.setBuffer(self.moe_shared_out_buf, 0, 2);
                enc.setBuffer(self.moe_shared_gate_buf, 0, 3);
                enc.setBuffer(if (use_res_fusion) self.h_buf else self.delta_buf, 0, 4);
                enc.setValue(MoeSwigluCombineParams{
                    .rows = rows,
                    .hidden = @intCast(c.hidden_size),
                    .top_k = @intCast(c.num_experts_per_tok),
                    .has_shared = if (mw.has_shared) 1 else 0,
                    .shared_gated = if (mw.shared_gate_vec != null) 1 else 0,
                    .add_res = if (use_res_fusion) 1 else 0,
                }, 5);
                enc.dispatchThreads(.{ .width = c.hidden_size, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            } else {
                // MLP gate+up -> SwiGLU (or GeGLU for Gemma) -> down
                if (use_res_fusion and !c.use_geglu and lw.gate_up.isQk4()) {
                    const gu_qk = lw.gate_up.qk4;
                    const small_inter = (c.intermediate_size <= 4096);
                    enc.setPipeline(if (small_inter) self.p.qmv_1_silu_mul_sk4 else self.p.qmv_1_silu_mul);
                    enc.setBuffer(self.normed_buf, 0, 0);
                    enc.setRef(gu_qk.ref, 1);
                    enc.setBuffer(self.act_buf, 0, 2);
                    enc.setValue(QkParams{
                        .M = 1,
                        .K = @intCast(gu_qk.k),
                        .N = @intCast(c.intermediate_size),
                        .G = @intCast(gu_qk.groups()),
                        .first_row = 0,
                        .sums_stride = 0,
                        .tile_first = 0,
                    }, 3);
                    if (small_inter) {
                        enc.dispatchGroups(.{ .width = c.intermediate_size / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    } else {
                        enc.dispatchGroups(.{ .width = c.intermediate_size / 32, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                    }
                    enc.barrier();
                } else {
                    self.dispatchQk(&enc, self.normed_buf.view(0), lw.gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, self.gu_parts);
                    enc.barrier();

                    enc.setPipeline(if (c.use_geglu) self.p.geglu_activate_sums else self.p.gu_activate_sums);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setBuffer(self.act_buf, 0, 1);
                    enc.setBuffer(self.sums_buf, 0, 2);
                    enc.setValue(MlpActParams{
                        .rows = rows,
                        .inter = @intCast(c.intermediate_size),
                        .sums_stride = self.sums_stride,
                    }, 3);
                    enc.dispatchGroups(.{ .width = c.intermediate_size / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();
                }

                if (use_res_fusion) {
                    self.dispatchQkOpt(&enc, self.act_buf.view(0), lw.down_proj, self.sums_buf.view(0), self.h_buf.view(0), rows, 1, true);
                } else {
                    self.dispatchQk(&enc, self.act_buf.view(0), lw.down_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                }
                enc.barrier();
            }

            // Post-MLP residual + next layer norm (or final_norm)
            if (li + 1 < c.num_layers) {
                if (c.has_post_norms) {
                    enc.setPipeline(self.p.norm_res_norm_sums);
                    enc.setBuffer(self.h_buf, 0, 0);
                    enc.setBuffer(self.delta_buf, 0, 1);
                    enc.setRef(lw.post_ff_norm, 2);
                    enc.setRef(lw.layer_scalar, 3);
                    enc.setRef(self.w.layers[li + 1].input_norm, 4);
                    enc.setBuffer(self.normed_buf, 0, 5);
                    enc.setBuffer(self.sums_buf, 0, 6);
                    enc.setValue(PostNormResParams{
                        .rows = rows,
                        .hidden = @intCast(c.hidden_size),
                        .sums_stride = norm_sums_stride,
                        .has_scalar = if (lw.has_layer_scalar) 1 else 0,
                        .eps = c.rms_eps,
                    }, 7);
                    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                } else if (use_res_fusion) {
                    self.dispatchRmsNorm1(&enc, self.h_buf.view(0), self.w.layers[li + 1].input_norm, self.normed_buf.view(0));
                } else {
                    enc.setPipeline(self.p.add_rms_norm_sums);
                    enc.setBuffer(self.h_buf, 0, 0);
                    enc.setBuffer(self.delta_buf, 0, 1);
                    enc.setRef(self.w.layers[li + 1].input_norm, 2);
                    enc.setBuffer(self.normed_buf, 0, 3);
                    enc.setBuffer(self.sums_buf, 0, 4);
                    enc.setValue(NormParams{
                        .rows = rows,
                        .hidden = @intCast(c.hidden_size),
                        .sums_stride = norm_sums_stride,
                        .eps = c.rms_eps,
                    }, 5);
                    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                }
                enc.barrier();

                // Capture hidden-state tap after specified layers for DFlash2 drafter
                if (self.taps_buf) |tb| {
                    if (tap_cursor < tap_layers.len and tap_layers[tap_cursor] == li) {
                        const u4_count: u32 = @intCast((@as(usize, rows) * c.hidden_size * 2) / 16);
                        enc.setPipeline(self.p.copy_u4);
                        enc.setBuffer(self.h_buf, 0, 0);
                        enc.setBuffer(tb, tap_cursor * self.taps_layer_stride, 1);
                        enc.setValue(CopyParams{ .count = u4_count }, 2);
                        enc.dispatchThreads(.{ .width = u4_count, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                        tap_cursor += 1;
                    }
                }
            } else if (want_logits) {
                const norm_rows: u32 = if (all_row_logits) rows else 1;
                const h_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * c.hidden_size * 2;
                if (c.has_post_norms) {
                    enc.setPipeline(self.p.norm_res_norm_sums);
                    enc.setBuffer(self.h_buf, h_off, 0);
                    enc.setBuffer(self.delta_buf, h_off, 1);
                    enc.setRef(lw.post_ff_norm, 2);
                    enc.setRef(lw.layer_scalar, 3);
                    enc.setRef(self.w.final_norm, 4);
                    enc.setBuffer(self.normed_buf, 0, 5);
                    enc.setBuffer(self.sums_buf, 0, 6);
                    enc.setValue(PostNormResParams{
                        .rows = norm_rows,
                        .hidden = @intCast(c.hidden_size),
                        .sums_stride = if (norm_rows == 1 and use_qmv_1) 0 else self.sums_stride,
                        .has_scalar = if (lw.has_layer_scalar) 1 else 0,
                        .eps = c.rms_eps,
                    }, 7);
                    enc.dispatchGroups(.{ .width = norm_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                } else if (use_res_fusion) {
                    self.dispatchRmsNorm1(&enc, self.h_buf.view(h_off), self.w.final_norm, self.normed_buf.view(0));
                } else {
                    enc.setPipeline(self.p.add_rms_norm_sums);
                    enc.setBuffer(self.h_buf, h_off, 0);
                    enc.setBuffer(self.delta_buf, h_off, 1);
                    enc.setRef(self.w.final_norm, 2);
                    enc.setBuffer(self.normed_buf, 0, 3);
                    enc.setBuffer(self.sums_buf, 0, 4);
                    enc.setValue(NormParams{
                        .rows = norm_rows,
                        .hidden = @intCast(c.hidden_size),
                        .sums_stride = if (norm_rows == 1 and use_qmv_1) 0 else self.sums_stride,
                        .eps = c.rms_eps,
                    }, 5);
                    enc.dispatchGroups(.{ .width = norm_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                }
                enc.barrier();
            }

            if ((li + 1) % commit_every == 0 and li + 1 < c.num_layers) {
                enc.updateFence(self.fence);
                enc.end();
                cb.commit();
                cb = self.ctx.beginCommandBuffer();
                enc = cb.beginCompute();
                enc.waitFence(self.fence);
            }
        }

        // 3. LM Head (+ optional final_logit_softcap) + Batched Multi-Core Argmax
        if (want_logits) {
            const logit_rows: u32 = if (all_row_logits) rows else 1;
            if (logit_rows == 1 and use_qmv_fused_1 and !need_full_logits and c.final_logit_softcap == 0.0 and self.w.lm_head.isQk4()) {
                // Super-fused LM Head + Stage-1 Argmax: eliminates 496 KB logits write/read + argmax_stage1!
                const lm_qk = self.w.lm_head.qk4;
                const lm_tiles: u32 = @intCast(lm_qk.tiles());
                enc.setPipeline(self.p.qmv_1_argmax);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setRef(lm_qk.ref, 1);
                enc.setBuffer(self.argmax_val_buf, 0, 2);
                enc.setBuffer(self.argmax_idx_buf, 0, 3);
                enc.setValue(QkParams{
                    .M = 1,
                    .K = @intCast(lm_qk.k),
                    .N = @intCast(c.vocab_size),
                    .G = @intCast(lm_qk.groups()),
                    .first_row = 0,
                    .sums_stride = 0,
                    .tile_first = 0,
                }, 4);
                enc.dispatchGroups(.{ .width = lm_tiles, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = lm_tiles, .rows = 1 };
                enc.setPipeline(self.p.argmax_stage2);
                enc.setBuffer(self.argmax_val_buf, 0, 0);
                enc.setBuffer(self.argmax_idx_buf, 0, 1);
                enc.setBuffer(self.out_tok_buf, 0, 2);
                enc.setBuffer(self.out_val_buf, 0, 3);
                enc.setValue(ap, 4);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                self.dispatchQk(&enc, self.normed_buf.view(0), self.w.lm_head, self.sums_buf.view(0), self.logits_buf.view(0), logit_rows, 1);
                enc.barrier();

                if (c.final_logit_softcap > 0.0) {
                    const lcnt: u32 = @intCast(@as(usize, logit_rows) * c.vocab_size);
                    enc.setPipeline(self.p.logit_softcap);
                    enc.setBuffer(self.logits_buf, 0, 0);
                    enc.setValue(SoftcapParams{ .count = lcnt, .cap = c.final_logit_softcap }, 1);
                    enc.dispatchThreads(.{ .width = lcnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                }

                const chunks: u32 = @intCast((c.vocab_size + 1023) / 1024);
                const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = chunks, .rows = logit_rows };
                enc.setPipeline(self.p.argmax_stage1);
                enc.setBuffer(self.logits_buf, 0, 0);
                enc.setBuffer(self.argmax_val_buf, 0, 1);
                enc.setBuffer(self.argmax_idx_buf, 0, 2);
                enc.setValue(ap, 3);
                enc.dispatchGroups(.{ .width = chunks, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.argmax_stage2);
                enc.setBuffer(self.argmax_val_buf, 0, 0);
                enc.setBuffer(self.argmax_idx_buf, 0, 1);
                enc.setBuffer(self.out_tok_buf, 0, 2);
                enc.setBuffer(self.out_val_buf, 0, 3);
                enc.setValue(ap, 4);
                enc.dispatchGroups(.{ .width = 1, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }

        enc.end();
        cb.commit();
        const encode_ms = nowMs() - t_start;

        try self.ctx.waitIdle();
        if (use_fused_gdn_1) {
            std.mem.swap(Buffer, &self.gdn_hist_buf, &self.gdn_hist_alt_buf);
        }
        const wall_ms = nowMs() - t_start;
        self.last_timing = .{ .wall_ms = wall_ms, .encode_ms = encode_ms };
    }

    fn executeErgo(
        self: *Model,
        rows: u32,
        want_logits: bool,
        all_row_logits: bool,
        is_tree: bool,
        t_start: f64,
    ) !void {
        if (all_row_logits and rows > 32) return error.BatchTooLarge;
        self.ergo_local_hwm = @max(self.ergo_local_hwm, self.pos + rows);
        const c = self.c;
        const ep = self.p.ergo.?;
        const commit_every: usize = if (std.c.getenv("ERGO_COMMIT_EVERY")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 8) else if (self.ctx.isMetal4() and c.num_layers >= 48) 8 else c.num_layers;
        const H: u32 = @intCast(c.hidden_size);
        const hd: u32 = @intCast(c.head_dim);
        const qkv_stride: u32 = @intCast(c.num_heads * c.head_dim + 2 * c.num_kv_heads * c.head_dim);
        const local_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
        const global_scale: f32 = local_scale * c.global_attention_scale;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // 1. Token Embedding -> FP32 residual stream + Layer 0 attention_norm -> BF16 normed_buf
        if (self.w.embed.bits == 8 and self.p.fitq != null) {
            const fp = self.p.fitq.?;
            enc.setPipeline(fp.embed_norm_int8);
            enc.setBuffer(self.tokens_buf, 0, 0);
            enc.setRef(self.w.embed.codes, 1);
            enc.setRef(self.w.embed.scales, 2);
            enc.setRef(self.w.layers[0].ergo.attention_norm, 3);
            enc.setBuffer(self.ergo_res_buf, 0, 4);
            enc.setBuffer(self.normed_buf, 0, 5);
            enc.setValue(FitqEmbedParams{
                .rows = rows,
                .hidden = H,
                .eps = c.rms_eps,
            }, 6);
            enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(ep.embed_norm);
            enc.setBuffer(self.tokens_buf, 0, 0);
            enc.setRef(self.w.embed.codes, 1);
            enc.setRef(self.w.layers[0].ergo.attention_norm, 2);
            enc.setBuffer(self.ergo_res_buf, 0, 3);
            enc.setBuffer(self.normed_buf, 0, 4);
            enc.setValue(ErgoEmbedParams{
                .rows = rows,
                .hidden = H,
                .embed_dtype = @backingInt(self.w.embed.sb_dtype),
                .eps = c.rms_eps,
            }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.barrier();

        // 2. 64 Ergo Transformer Layers (48 local sliding-window RoPE + 16 global NoPE; L00 dense, L01..L63 MoE)
        var local_idx: usize = 0;
        var global_idx: usize = 0;
        var tap_cursor: usize = 0;

        var cur_rows: u32 = rows;
        var meta_off: usize = 0;
        var prequant_norm_i8: bool = false;
        var fitq_pre_rotated: bool = false;
        var fitq_pending_inv_r: bool = false;
        const fitq_fuse_rht: bool = (fitqEnvU32("ERGO_FITQ_FUSE_RHT", 1) != 0) and (self.p.fitq != null and self.p.fitq.?.fast != null);
        const fitq_overlap_moe: bool = (fitqEnvU32("ERGO_FITQ_OVERLAP_MOE", 1) != 0) and (self.p.fitq != null and self.p.fitq.?.fast != null);
        const fitq_use_indirect: bool = (fitqEnvU32("ERGO_FITQ_INDIRECT", 1) != 0);
        const v10_par_b: u32 = if (self.p.fitq != null and self.p.fitq.?.fast != null) fitqEnvU32("ERGO_FITQ_V10_PAR_B", 1) else 0;
        const v10_fast_rht: bool = (fitqEnvU32("ERGO_FITQ_V10_FAST_RHT", 0) != 0);
        for (0..c.num_layers) |li| {
            const el = self.w.layers[li].ergo;

            // Optional Ergo-dspark aux hidden state capture: bf16(residual) before layer l (or after if ergo_tap_after)
            if (!self.ergo_tap_after) {
                if (self.taps_buf) |tbuf| {
                    if (tap_cursor < ergo_mod.dspark_target_layers.len and li == ergo_mod.dspark_target_layers[tap_cursor]) {
                        const cnt: u32 = cur_rows * H;
                        enc.setPipeline(ep.f32_to_bf16);
                        enc.setBuffer(self.ergo_res_buf, 0, 0);
                        enc.setBuffer(tbuf, tap_cursor * self.taps_layer_stride, 1);
                        enc.setValue(cnt, 2);
                        enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        tap_cursor += 1;
                    }
                }
            }

            // Final layer (L63, above all dspark taps): non-final rows only need K/V cache populated.
            if (li + 1 == c.num_layers and cur_rows > 1 and !all_row_logits and !self.ergo_ms_batch_active and self.ergo_ms_prefill_stream == null and (el.wqkv == .q8 or el.wqkv == .fitq) and std.c.getenv("ERGO_NO_LAST_LAYER_SKIP") == null) {
                const q_dim: usize = c.num_heads * hd;
                const kv_dim: usize = c.num_kv_heads * hd;
                const ok_skip: bool = switch (el.wqkv) {
                    .q8 => |qm| qm.n == q_dim + 2 * kv_dim and (qm.k & 31) == 0,
                    .fitq => |fm| fm.n == q_dim + 2 * kv_dim and (q_dim & 127) == 0 and ((2 * kv_dim) & 127) == 0,
                    else => false,
                };
                if (ok_skip and (!want_logits or !self.ergo_tap_after or self.taps_buf == null)) {
                    const kv_rows: u32 = if (want_logits) (cur_rows - 1) else cur_rows;
                    if (el.wqkv == .q8) {
                        const qm = el.wqkv.q8;
                        const kv_mat = w_mod.Q8Matrix{
                            .codes = qm.codes.at(q_dim * qm.k),
                            .scales = if (qm.per_row) qm.scales.at(q_dim * 4) else qm.scales.at(q_dim * (qm.k / 32) * 2),
                            .n = @intCast(2 * kv_dim),
                            .k = qm.k,
                            .per_row = qm.per_row,
                            .rht512 = qm.rht512,
                        };
                        self.dispatchQ8(&enc, self.normed_buf.view(0), kv_mat, self.proj_big_buf.view(0), kv_rows, false, false);
                    } else {
                        const fm = el.wqkv.fitq;
                        const w_off: usize = if (fm.is_plain8) (q_dim * fm.k) else ((q_dim / 16) * (fm.k / 16) * fm.w_words * 4);
                        const kv_fmat = FitqMatrix{
                            .weights = fm.weights.at(w_off),
                            .s_row = fm.s_row.at(q_dim * 2),
                            .sign_in = fm.sign_in,
                            .out_signs = if (fm.out_signs) |os| os.at(q_dim / 8) else null,
                            .n = @intCast(2 * kv_dim),
                            .k = fm.k,
                            .w_words = fm.w_words,
                            .code_id = fm.code_id,
                            .unit = fm.unit,
                            .rot_in = fm.rot_in,
                            .rot_out = fm.rot_out,
                            .is_plain8 = fm.is_plain8,
                        };
                        self.dispatchFitqLinear(&enc, self.normed_buf.view(0), kv_fmat, self.proj_big_buf.view(0), kv_rows, false);
                    }
                    enc.barrier();

                    if (el.is_local) {
                        const k_ref_s = self.ergo_local_k_buf.view(local_idx * self.ergo_local_kv_stride);
                        const v_ref_s = self.ergo_local_v_buf.view(local_idx * self.ergo_local_kv_stride);
                        enc.setPipeline(ep.qk_norm_rope);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(el.q_norm, 1);
                        enc.setRef(el.k_norm, 2);
                        enc.setBuffer(self.inv_freq_buf, 0, 3);
                        enc.setBuffer(self.positions_buf, 0, 4);
                        enc.setBuffer(self.kv_slots_buf, 0, 5);
                        enc.setBuffer(self.attn_q_buf, 0, 6);
                        enc.setRef(k_ref_s, 7);
                        enc.setRef(v_ref_s, 8);
                        enc.setValue(ErgoQkRopeParams{
                            .rows = kv_rows,
                            .num_heads = 0,
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .head_dim = hd,
                            .qkv_stride = @intCast(2 * kv_dim),
                            .use_rope = 1,
                            .ring_size = self.ergo_local_ring_size,
                            .eps = c.rms_eps,
                        }, 9);
                        enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = kv_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        const k_ref_s = self.k_cache_buf.view(global_idx * self.kv_layer_stride);
                        const v_ref_s = self.v_cache_buf.view(global_idx * self.kv_layer_stride);
                        const gqk_p = ErgoGlobalQkParams{
                            .rows = kv_rows,
                            .num_heads = 0,
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .head_dim = hd,
                            .qkv_stride = @intCast(2 * kv_dim),
                            .max_ctx = self.max_context,
                            .h128_mode = self.ergo_kv_h128,
                            .eps = c.rms_eps,
                        };
                        if (self.ergo_kv_q8) {
                            enc.setPipeline(ep.qk_norm_global_hm_i8);
                            enc.setBuffer(self.proj_big_buf, 0, 0);
                            enc.setRef(el.q_norm, 1);
                            enc.setRef(el.k_norm, 2);
                            enc.setBuffer(self.kv_slots_buf, 0, 3);
                            enc.setBuffer(self.attn_q_buf, 0, 4);
                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 5);
                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 6);
                            enc.setRef(k_ref_s, 7);
                            enc.setRef(k_ref_s.at(self.ergo_kv_sc_off), 8);
                            enc.setRef(v_ref_s, 9);
                            enc.setRef(v_ref_s.at(self.ergo_kv_sc_off), 10);
                            enc.setValue(gqk_p, 11);
                        } else {
                            enc.setPipeline(ep.qk_norm_global_hm_bf16);
                            enc.setBuffer(self.proj_big_buf, 0, 0);
                            enc.setRef(el.q_norm, 1);
                            enc.setRef(el.k_norm, 2);
                            enc.setBuffer(self.kv_slots_buf, 0, 3);
                            enc.setBuffer(self.attn_q_buf, 0, 4);
                            enc.setRef(k_ref_s, 5);
                            enc.setRef(v_ref_s, 6);
                            enc.setValue(gqk_p, 7);
                        }
                        enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = kv_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    if (!want_logits) {
                        if (el.is_local) local_idx += 1 else global_idx += 1;
                        break;
                    }
                    // Copy ONLY the single final row (rows - 1) to row 0 and finish L63 with cur_rows = 1!
                    const last_r: usize = @as(usize, cur_rows) - 1;
                    const n_u4_bf16: u32 = H / 8;
                    const n_u4_f32: u32 = H / 4;
                    enc.setPipeline(self.p.copy_u4);
                    enc.setBuffer(self.normed_buf, last_r * H * 2, 0);
                    enc.setBuffer(self.normed_buf, 0, 1);
                    enc.setValue(CopyParams{ .count = n_u4_bf16 }, 2);
                    enc.dispatchThreads(.{ .width = n_u4_bf16, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.setPipeline(self.p.copy_u4);
                    enc.setBuffer(self.ergo_res_buf, last_r * H * 4, 0);
                    enc.setBuffer(self.ergo_res_buf, 0, 1);
                    enc.setValue(CopyParams{ .count = n_u4_f32 }, 2);
                    enc.dispatchThreads(.{ .width = n_u4_f32, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    meta_off = last_r * 4;
                    cur_rows = 1;
                    prequant_norm_i8 = false;
                    fitq_pre_rotated = false;
                    fitq_pending_inv_r = false;
                }
            }

            // 2a. ErgoAttention: wqkv -> QK RMSNorm + Interleaved RoPE (local) / NoPE Head-Major (global) -> Flash GQA -> wo
            const can_fuse_wqkv = (fitqEnvU32("ERGO_FITQ_V9_FUSE_WQKV", 1) != 0) and
                (self.p.fitq != null and self.p.fitq.?.fast != null) and
                (cur_rows <= 16) and (el.wqkv == .fitq) and
                (c.num_heads == 64 and c.num_kv_heads == 8 and hd == 128 and qkv_stride == 10240) and
                (el.wqkv.fitq.rot_in == 1024 and el.wqkv.fitq.rot_out == 128 and el.wqkv.fitq.n == qkv_stride and (el.wqkv.fitq.k & 1023) == 0) and
                (el.wqkv.fitq.is_plain8 or (el.wqkv.fitq.code_id >= 2 and el.wqkv.fitq.code_id <= 6)) and
                (el.is_local or !self.ergo_kv_q8);
            var wqkv_fused: ?FitqWqkvMatmulRes = null;
            if (can_fuse_wqkv) {
                wqkv_fused = self.dispatchFitqWqkvMatmul(&enc, self.p.fitq.?.fast.?, self.normed_buf.view(0), el.wqkv.fitq, cur_rows, fitq_pre_rotated);
            } else if (prequant_norm_i8 and el.wqkv == .q8 and self.wantQ8PrefillI8(cur_rows, el.wqkv.q8)) {
                self.dispatchQ8PreQuant(&enc, el.wqkv.q8, self.proj_big_buf.view(0), cur_rows, false, false);
            } else if (fitq_pre_rotated and el.wqkv == .fitq) {
                self.dispatchFitqLinearEx(&enc, self.normed_buf.view(0), el.wqkv.fitq, self.proj_big_buf.view(0), cur_rows, false, false, true);
            } else {
                self.dispatchQk(&enc, self.normed_buf.view(0), el.wqkv, self.sums_buf.view(0), self.proj_big_buf.view(0), cur_rows, 1);
            }
            prequant_norm_i8 = false;
            fitq_pre_rotated = false;
            enc.barrier();

            const fuse_wo_rht = fitq_fuse_rht and (cur_rows <= 16) and (c.num_heads == 64) and (hd == 128) and
                (el.wo == .fitq) and (el.wo.fitq.rot_in == 1024) and (el.wo.fitq.sign_in != null);

            if (el.is_local) {
                const cur_lidx = local_idx;
                local_idx += 1;
                const w_local: u32 = @intCast(c.local_attention_window);

                if (self.ergo_ms_batch_active) {
                    const ms_k_ref = self.ergo_ms_local_k_buf.?.view(cur_lidx * self.ergo_ms_local_layer_stride);
                    const ms_v_ref = self.ergo_ms_local_v_buf.?.view(cur_lidx * self.ergo_ms_local_layer_stride);
                    if (wqkv_fused) |wf| {
                        const ff = self.p.fitq.?.fast.?;
                        const dummy = self.w.fitq_store.?.dummyRef();
                        const wm = el.wqkv.fitq;
                        enc.setPipeline(if (fitq_pending_inv_r) ff.wqkv_reduce_rht_qk_norm_invr else ff.wqkv_reduce_rht_qk_norm);
                        enc.setBuffer(wf.part, 0, 0);
                        enc.setRef(wm.s_row, 1);
                        enc.setRef(wm.out_signs orelse dummy, 2);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                        enc.setRef(el.q_norm, 4);
                        enc.setRef(el.k_norm, 5);
                        enc.setBuffer(self.inv_freq_buf, 0, 6);
                        enc.setBuffer(self.positions_buf, 0, 7);
                        enc.setBuffer(self.kv_slots_buf, 0, 8);
                        enc.setBuffer(self.attn_q_buf, 0, 9);
                        enc.setRef(ms_k_ref, 10);
                        enc.setRef(ms_v_ref, 11);
                        enc.setValue(FitqWqkvPostParams{
                            .rows = cur_rows,
                            .n_kblks = wm.k >> 10,
                            .dim = wm.n,
                            .split_k = wf.sk,
                            .code_id = wf.code_id,
                            .unit = if (wm.is_plain8) 1.0 else wm.unit,
                            .has_sign = if (wm.out_signs != null) 1 else 0,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .ring_size = 0,
                            .max_ctx = self.max_context,
                            .is_local = 1,
                            .eps = c.rms_eps,
                            .pad0 = if (fitq_pending_inv_r) 1 else 0,
                        }, 12);
                        if (fitq_pending_inv_r) enc.setBuffer(self.fitq_sq_part_buf, 49152, 13);
                        fitq_pending_inv_r = false;
                        enc.dispatchGroups(.{ .width = c.num_heads + 2 * c.num_kv_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    } else {
                        enc.setPipeline(ep.qk_norm_rope);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(el.q_norm, 1);
                        enc.setRef(el.k_norm, 2);
                        enc.setBuffer(self.inv_freq_buf, 0, 3);
                        enc.setBuffer(self.positions_buf, 0, 4);
                        enc.setBuffer(self.kv_slots_buf, 0, 5);
                        enc.setBuffer(self.attn_q_buf, 0, 6);
                        enc.setRef(ms_k_ref, 7);
                        enc.setRef(ms_v_ref, 8);
                        enc.setValue(ErgoQkRopeParams{
                            .rows = cur_rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .head_dim = hd,
                            .qkv_stride = qkv_stride,
                            .use_rope = 1,
                            .ring_size = 0, // precomputed physical slots: stream_id * ms_ring + (pos % ms_ring)
                            .eps = c.rms_eps,
                        }, 9);
                        enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    }
                    enc.barrier();

                    const sp_k: u32 = if (self.ergo_ms_max_ctx_seen >= 256) 8 else 4;
                    enc.setPipeline(ep.flash_attn_local_batched);
                    enc.setBuffer(self.attn_q_buf, 0, 0);
                    enc.setRef(ms_k_ref, 1);
                    enc.setRef(ms_v_ref, 2);
                    enc.setBuffer(self.seq_lens_buf, 0, 3);
                    enc.setBuffer(self.ergo_ms_local_bases_buf, 0, 4);
                    enc.setBuffer(self.ergo_attn_part_o_buf, 0, 5);
                    enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 6);
                    enc.setValue(ErgoBatchedLocalAttnParams{
                        .rows = cur_rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .ring_size = self.ergo_ms_local_ring_size,
                        .sliding_window = w_local,
                        .split_k = sp_k,
                        .scale = local_scale,
                    }, 7);
                    enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = cur_rows }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    if (fuse_wo_rht) {
                        self.dispatchFitqFaMergeRht(&enc, self.p.fitq.?.fast.?, el.wo.fitq, cur_rows, @intCast(c.num_heads), sp_k, 0);
                        fitq_pre_rotated = true;
                    } else {
                        enc.setPipeline(ep.flash_attn_merge);
                        enc.setBuffer(self.ergo_attn_part_o_buf, 0, 0);
                        enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 1);
                        enc.setBuffer(self.act_buf, 0, 2);
                        enc.setValue(ErgoAttnSplitParams{
                            .rows = cur_rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .ring_size = self.ergo_ms_local_ring_size,
                            .sliding_window = w_local,
                            .split_k = sp_k,
                            .scale = local_scale,
                            .tree_base_pos = 0xFFFFFFFF,
                        }, 3);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    }
                    enc.barrier();
                } else {
                const is_ms_pf = (self.ergo_ms_prefill_stream != null);
                const ring_k_ref = if (is_ms_pf)
                    self.ergo_ms_local_k_buf.?.view(cur_lidx * self.ergo_ms_local_layer_stride + @as(usize, self.ergo_ms_prefill_stream.?) * self.ergo_ms_local_stream_stride)
                else
                    self.ergo_local_k_buf.view(cur_lidx * self.ergo_local_kv_stride);
                const ring_v_ref = if (is_ms_pf)
                    self.ergo_ms_local_v_buf.?.view(cur_lidx * self.ergo_ms_local_layer_stride + @as(usize, self.ergo_ms_prefill_stream.?) * self.ergo_ms_local_stream_stride)
                else
                    self.ergo_local_v_buf.view(cur_lidx * self.ergo_local_kv_stride);
                const target_ring_sz: u32 = if (is_ms_pf) self.ergo_ms_local_ring_size else self.ergo_local_ring_size;

                const use_local_stage = is_ms_pf or (cur_rows + w_local > target_ring_sz);
                const k_ref = if (use_local_stage) self.ergo_local_stage_k_buf.view(0) else ring_k_ref;
                const v_ref = if (use_local_stage) self.ergo_local_stage_v_buf.view(0) else ring_v_ref;
                const ring_sz: u32 = if (use_local_stage) self.ergo_local_stage_size else target_ring_sz;

                if (use_local_stage and self.pos > 0) {
                    const n_prev: u32 = @min(self.pos, w_local);
                    enc.setPipeline(ep.local_kv_copy);
                    enc.setRef(ring_k_ref, 0);
                    enc.setRef(ring_v_ref, 1);
                    enc.setRef(k_ref, 2);
                    enc.setRef(v_ref, 3);
                    enc.setValue(ErgoLocalCopyParams{
                        .pos_start = self.pos - n_prev,
                        .count = n_prev,
                        .src_ring = target_ring_sz,
                        .dst_ring = self.ergo_local_stage_size,
                        .kv_width = @intCast(c.kvProjOut()),
                    }, 4);
                    enc.dispatchGroups(.{ .width = n_prev, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                }

                if (wqkv_fused) |wf| {
                    const ff = self.p.fitq.?.fast.?;
                    const dummy = self.w.fitq_store.?.dummyRef();
                    const wm = el.wqkv.fitq;
                    enc.setPipeline(if (fitq_pending_inv_r) ff.wqkv_reduce_rht_qk_norm_invr else ff.wqkv_reduce_rht_qk_norm);
                    enc.setBuffer(wf.part, 0, 0);
                    enc.setRef(wm.s_row, 1);
                    enc.setRef(wm.out_signs orelse dummy, 2);
                    enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                    enc.setRef(el.q_norm, 4);
                    enc.setRef(el.k_norm, 5);
                    enc.setBuffer(self.inv_freq_buf, 0, 6);
                    enc.setBuffer(self.positions_buf, meta_off, 7);
                    enc.setBuffer(self.kv_slots_buf, meta_off, 8);
                    enc.setBuffer(self.attn_q_buf, 0, 9);
                    enc.setRef(k_ref, 10);
                    enc.setRef(v_ref, 11);
                    enc.setValue(FitqWqkvPostParams{
                        .rows = cur_rows,
                        .n_kblks = wm.k >> 10,
                        .dim = wm.n,
                        .split_k = wf.sk,
                        .code_id = wf.code_id,
                        .unit = if (wm.is_plain8) 1.0 else wm.unit,
                        .has_sign = if (wm.out_signs != null) 1 else 0,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .ring_size = ring_sz,
                        .max_ctx = self.max_context,
                        .is_local = 1,
                        .eps = c.rms_eps,
                        .pad0 = if (fitq_pending_inv_r) 1 else 0,
                    }, 12);
                    if (fitq_pending_inv_r) enc.setBuffer(self.fitq_sq_part_buf, 49152, 13);
                    fitq_pending_inv_r = false;
                    enc.dispatchGroups(.{ .width = c.num_heads + 2 * c.num_kv_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                } else {
                    enc.setPipeline(ep.qk_norm_rope);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setRef(el.q_norm, 1);
                    enc.setRef(el.k_norm, 2);
                    enc.setBuffer(self.inv_freq_buf, 0, 3);
                    enc.setBuffer(self.positions_buf, meta_off, 4);
                    enc.setBuffer(self.kv_slots_buf, meta_off, 5);
                    enc.setBuffer(self.attn_q_buf, 0, 6);
                    enc.setRef(k_ref, 7);
                    enc.setRef(v_ref, 8);
                    enc.setValue(ErgoQkRopeParams{
                        .rows = cur_rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .head_dim = hd,
                        .qkv_stride = qkv_stride,
                        .use_rope = 1,
                        .ring_size = ring_sz,
                        .eps = c.rms_eps,
                    }, 9);
                    enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                }
                enc.barrier();

                if (cur_rows <= 16 and c.num_heads == 64 and c.num_kv_heads == 8 and hd == 128) {
                    const eff_ctx: u32 = @min(self.pos + rows, w_local);
                    const sp_k: u32 = if (eff_ctx >= 512) 16 else if (eff_ctx >= 256) fitqEnvU32("ERGO_FA_SPK_256", 8) else fitqEnvU32("ERGO_FA_SPK_SMALL", 4);
                    const sp_p = ErgoAttnSplitParams{
                        .rows = cur_rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .ring_size = ring_sz,
                        .sliding_window = w_local,
                        .split_k = sp_k,
                        .scale = local_scale,
                        .tree_base_pos = if (is_tree and meta_off == 0) self.pos else 0xFFFFFFFF,
                    };
                    const use_nax_sp = (cur_rows >= 2) and (ep.flash_attn_gqa8_nax_split != null) and (std.c.getenv("ERGO_NO_FA_NAX_SPLIT") == null);
                    if (use_nax_sp) {
                        const nax_z: u32 = (cur_rows + 7) / 8;
                        enc.setPipeline(ep.flash_attn_gqa8_nax_split.?);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                        enc.setBuffer(self.ergo_attn_part_o_buf, 0, 4);
                        enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 5);
                        enc.setValue(sp_p, 6);
                        enc.setBuffer(self.tree_masks_buf, 0, 7);
                        enc.setBuffer(self.positions_buf, meta_off, 8);
                        enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = nax_z }, .{ .width = 128, .height = 1, .depth = 1 });
                    } else {
                        const use_r4 = (cur_rows >= 2);
                        const z_grp: u32 = if (use_r4) (cur_rows + 3) / 4 else cur_rows;
                        enc.setPipeline(if (use_r4) ep.flash_attn_gqa8_split_r4 else ep.flash_attn_gqa8_split);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                        enc.setBuffer(self.ergo_attn_part_o_buf, 0, 4);
                        enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 5);
                        enc.setValue(sp_p, 6);
                        enc.setBuffer(self.tree_masks_buf, 0, 7);
                        enc.setBuffer(self.positions_buf, meta_off, 8);
                        enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = z_grp }, .{ .width = 256, .height = 1, .depth = 1 });
                    }
                    enc.barrier();

                    if (fuse_wo_rht) {
                        self.dispatchFitqFaMergeRht(&enc, self.p.fitq.?.fast.?, el.wo.fitq, cur_rows, @intCast(c.num_heads), sp_k, 0);
                        fitq_pre_rotated = true;
                    } else {
                        enc.setPipeline(ep.flash_attn_merge);
                        enc.setBuffer(self.ergo_attn_part_o_buf, 0, 0);
                        enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 1);
                        enc.setBuffer(self.act_buf, 0, 2);
                        enc.setValue(sp_p, 3);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    }
                    enc.barrier();
                } else if (ep.flash_attn_prefill_nax != null and c.head_dim == 128 and c.num_heads % 4 == 0 and (c.num_heads / c.num_kv_heads) % 4 == 0 and std.c.getenv("ERGO_NO_FA_NAX") == null) {
                    const fa_fuse_i8 = (ep.flash_attn_prefill_nax_i8 != null) and (el.wo == .q8) and !el.wo.q8.per_row and self.wantQ8PrefillI8(cur_rows, el.wo.q8);
                    if (fa_fuse_i8) {
                        const wo_sc_off: usize = (@as(usize, cur_rows) * el.wo.q8.k + 255) & ~@as(usize, 255);
                        enc.setPipeline(ep.flash_attn_prefill_nax_i8.?);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                        enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                        enc.setValue(ErgoAttnParams{
                            .rows = cur_rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .ring_size = ring_sz,
                            .sliding_window = w_local,
                            .scale = local_scale,
                        }, 5);
                        enc.setBuffer(self.ergo_moe_xrot_buf, wo_sc_off, 6);
                        enc.dispatchGroups(.{ .width = c.num_heads / 4, .height = (cur_rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                        prequant_norm_i8 = true;
                    } else {
                        enc.setPipeline(ep.flash_attn_prefill_nax.?);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                        enc.setBuffer(self.act_buf, 0, 4);
                        enc.setValue(ErgoAttnParams{
                            .rows = cur_rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .ring_size = ring_sz,
                            .sliding_window = w_local,
                            .scale = local_scale,
                        }, 5);
                        enc.dispatchGroups(.{ .width = c.num_heads / 4, .height = (cur_rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                } else {
                    enc.setPipeline(ep.flash_attn);
                    enc.setBuffer(self.attn_q_buf, 0, 0);
                    enc.setRef(k_ref, 1);
                    enc.setRef(v_ref, 2);
                    enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                    enc.setBuffer(self.act_buf, 0, 4);
                    enc.setValue(ErgoAttnParams{
                        .rows = cur_rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .ring_size = ring_sz,
                        .sliding_window = w_local,
                        .scale = local_scale,
                    }, 5);
                    enc.dispatchGroups(.{ .width = c.num_heads, .height = cur_rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                }

                if (use_local_stage) {
                    const pos_end: u32 = self.pos + cur_rows;
                    const n_keep: u32 = @min(pos_end, target_ring_sz);
                    enc.setPipeline(ep.local_kv_copy);
                    enc.setRef(k_ref, 0);
                    enc.setRef(v_ref, 1);
                    enc.setRef(ring_k_ref, 2);
                    enc.setRef(ring_v_ref, 3);
                    enc.setValue(ErgoLocalCopyParams{
                        .pos_start = pos_end - n_keep,
                        .count = n_keep,
                        .src_ring = self.ergo_local_stage_size,
                        .dst_ring = target_ring_sz,
                        .kv_width = @intCast(c.kvProjOut()),
                    }, 4);
                    enc.dispatchGroups(.{ .width = n_keep, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                }
                } // end !ergo_ms_batch_active
            } else {
                // Global NoPE layer: Head-Major [kv_head, max_context, 128] (BF16 lossless OR INT8/H128!)
                const cur_gidx = global_idx;
                global_idx += 1;
                const g_off_tok: usize = if (!self.ergo_ms_batch_active and self.ergo_ms_prefill_stream != null) self.ergo_ms_prefill_global_base else 0;
                const g_elem_b: usize = if (self.ergo_kv_q8) 1 else 2;
                const k_ref = self.k_cache_buf.view(cur_gidx * self.kv_layer_stride + g_off_tok * hd * g_elem_b);
                const v_ref = self.v_cache_buf.view(cur_gidx * self.kv_layer_stride + g_off_tok * hd * g_elem_b);
                const k_sc_ref = self.k_cache_buf.view(cur_gidx * self.kv_layer_stride + self.ergo_kv_sc_off + g_off_tok * 4);
                const v_sc_ref = self.v_cache_buf.view(cur_gidx * self.kv_layer_stride + self.ergo_kv_sc_off + g_off_tok * 4);

                // Disjoint Q_i8 + Q_sc offsets inside ergo_moe_xrot_buf (above any wo OUT_I8 at offset 0!)
                const q_i8_off: usize = align256(@as(usize, cur_rows) * c.num_heads * hd + @as(usize, cur_rows) * c.num_heads * 4 + 256);
                const q_sc_off: usize = align256(q_i8_off + @as(usize, cur_rows) * c.num_heads * hd);
                const gqk_p = ErgoGlobalQkParams{
                    .rows = cur_rows,
                    .num_heads = @intCast(c.num_heads),
                    .num_kv_heads = @intCast(c.num_kv_heads),
                    .head_dim = hd,
                    .qkv_stride = qkv_stride,
                    .max_ctx = self.max_context,
                    .h128_mode = self.ergo_kv_h128,
                    .eps = c.rms_eps,
                };
                if (wqkv_fused) |wf| {
                    const ff = self.p.fitq.?.fast.?;
                    const dummy = self.w.fitq_store.?.dummyRef();
                    const wm = el.wqkv.fitq;
                    enc.setPipeline(if (fitq_pending_inv_r) ff.wqkv_reduce_rht_qk_norm_invr else ff.wqkv_reduce_rht_qk_norm);
                    enc.setBuffer(wf.part, 0, 0);
                    enc.setRef(wm.s_row, 1);
                    enc.setRef(wm.out_signs orelse dummy, 2);
                    enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                    enc.setRef(el.q_norm, 4);
                    enc.setRef(el.k_norm, 5);
                    enc.setBuffer(self.inv_freq_buf, 0, 6);
                    enc.setBuffer(self.positions_buf, 0, 7);
                    enc.setBuffer(if (self.ergo_ms_batch_active) self.ergo_ms_global_kv_slots_buf else self.kv_slots_buf, if (self.ergo_ms_batch_active) 0 else meta_off, 8);
                    enc.setBuffer(self.attn_q_buf, 0, 9);
                    enc.setRef(k_ref, 10);
                    enc.setRef(v_ref, 11);
                    enc.setValue(FitqWqkvPostParams{
                        .rows = cur_rows,
                        .n_kblks = wm.k >> 10,
                        .dim = wm.n,
                        .split_k = wf.sk,
                        .code_id = wf.code_id,
                        .unit = if (wm.is_plain8) 1.0 else wm.unit,
                        .has_sign = if (wm.out_signs != null) 1 else 0,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .ring_size = 0,
                        .max_ctx = self.max_context,
                        .is_local = 0,
                        .eps = c.rms_eps,
                        .pad0 = if (fitq_pending_inv_r) 1 else 0,
                    }, 12);
                    if (fitq_pending_inv_r) enc.setBuffer(self.fitq_sq_part_buf, 49152, 13);
                    fitq_pending_inv_r = false;
                    enc.dispatchGroups(.{ .width = c.num_heads + 2 * c.num_kv_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                } else {
                    if (self.ergo_kv_q8) {
                        enc.setPipeline(ep.qk_norm_global_hm_i8);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(el.q_norm, 1);
                        enc.setRef(el.k_norm, 2);
                        enc.setBuffer(if (self.ergo_ms_batch_active) self.ergo_ms_global_kv_slots_buf else self.kv_slots_buf, if (self.ergo_ms_batch_active) 0 else meta_off, 3);
                        enc.setBuffer(self.attn_q_buf, 0, 4);
                        enc.setBuffer(self.ergo_moe_xrot_buf, q_i8_off, 5);
                        enc.setBuffer(self.ergo_moe_xrot_buf, q_sc_off, 6);
                        enc.setRef(k_ref, 7);
                        enc.setRef(k_sc_ref, 8);
                        enc.setRef(v_ref, 9);
                        enc.setRef(v_sc_ref, 10);
                        enc.setValue(gqk_p, 11);
                    } else {
                        enc.setPipeline(ep.qk_norm_global_hm_bf16);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(el.q_norm, 1);
                        enc.setRef(el.k_norm, 2);
                        enc.setBuffer(if (self.ergo_ms_batch_active) self.ergo_ms_global_kv_slots_buf else self.kv_slots_buf, if (self.ergo_ms_batch_active) 0 else meta_off, 3);
                        enc.setBuffer(self.attn_q_buf, 0, 4);
                        enc.setRef(k_ref, 5);
                        enc.setRef(v_ref, 6);
                        enc.setValue(gqk_p, 7);
                    }
                    enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                }
                enc.barrier();

                const h128_v: u32 = if (self.ergo_kv_q8 and self.ergo_kv_h128 >= 2) 1 else 0;
                const eff_ctx: u32 = self.pos + rows;
                const allow_nax_sp = (std.c.getenv("ERGO_NO_FA_NAX_SPLIT") == null);

                if (self.ergo_ms_batch_active) {
                    const sp_k: u32 = if (self.ergo_ms_max_ctx_seen >= 1024) 16 else if (self.ergo_ms_max_ctx_seen >= 256) 8 else 4;
                    const bg_p = ErgoBatchedGlobalAttnParams{
                        .rows = cur_rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .max_ctx = self.max_context,
                        .prefix_len = self.ergo_ms_prefix_len,
                        .split_k = sp_k,
                        .scale = global_scale,
                    };
                    if (self.ergo_kv_q8) {
                        enc.setPipeline(ep.flash_attn_global_hm_batched_i8);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setRef(k_sc_ref, 3);
                        enc.setRef(v_sc_ref, 4);
                        enc.setBuffer(self.ergo_ms_suffix_lens_buf, 0, 5);
                        enc.setBuffer(self.ergo_ms_global_bases_buf, 0, 6);
                        enc.setBuffer(self.ergo_attn_part_o_buf, 0, 7);
                        enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 8);
                        enc.setValue(bg_p, 9);
                    } else {
                        enc.setPipeline(ep.flash_attn_global_hm_batched_bf16);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setBuffer(self.ergo_ms_suffix_lens_buf, 0, 3);
                        enc.setBuffer(self.ergo_ms_global_bases_buf, 0, 4);
                        enc.setBuffer(self.ergo_attn_part_o_buf, 0, 5);
                        enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 6);
                        enc.setValue(bg_p, 7);
                    }
                    enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = cur_rows }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    if (fuse_wo_rht) {
                        self.dispatchFitqFaMergeRht(&enc, self.p.fitq.?.fast.?, el.wo.fitq, cur_rows, @intCast(c.num_heads), sp_k, h128_v);
                        fitq_pre_rotated = true;
                    } else {
                        enc.setPipeline(ep.flash_attn_merge_hm);
                        enc.setBuffer(self.ergo_attn_part_o_buf, 0, 0);
                        enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 1);
                        enc.setBuffer(self.act_buf, 0, 2);
                        enc.setValue(ErgoGlobalSplitParams{
                            .rows = cur_rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .max_ctx = self.max_context,
                            .split_k = sp_k,
                            .scale = global_scale,
                            .tree_base_pos = 0xFFFFFFFF,
                            .h128_v = h128_v,
                        }, 3);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    }
                    enc.barrier();
                } else if (cur_rows <= 16 and c.num_heads == 64 and c.num_kv_heads == 8 and hd == 128) {
                    const use_dec1_nax = (cur_rows == 1) and (eff_ctx >= 512) and allow_nax_sp and (!is_tree or meta_off != 0) and
                        (if (self.ergo_kv_q8) ep.flash_attn_dec1_i8_hm_nax != null else ep.flash_attn_dec1_bf16_hm_nax != null);
                    if (use_dec1_nax) {
                        const tg_sp: u32 = if (self.ergo_kv_q8)
                            (if (eff_ctx >= 32768) @as(u32, 30) else if (eff_ctx >= 8192) @as(u32, 20) else @as(u32, 10))
                        else
                            (if (eff_ctx >= 16384) @as(u32, 20) else if (eff_ctx >= 4096) @as(u32, 10) else @as(u32, 5));
                        const sp_p = ErgoGlobalSplitParams{
                            .rows = 1,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .max_ctx = self.max_context,
                            .split_k = tg_sp * 4,
                            .scale = global_scale,
                            .tree_base_pos = 0xFFFFFFFF,
                            .h128_v = h128_v,
                        };
                        if (self.ergo_kv_q8) {
                            enc.setPipeline(ep.flash_attn_dec1_i8_hm_nax.?);
                            enc.setBuffer(self.ergo_moe_xrot_buf, q_i8_off, 0);
                            enc.setBuffer(self.ergo_moe_xrot_buf, q_sc_off, 1);
                            enc.setRef(k_ref, 2);
                            enc.setRef(v_ref, 3);
                            enc.setRef(k_sc_ref, 4);
                            enc.setRef(v_sc_ref, 5);
                            enc.setBuffer(self.seq_lens_buf, meta_off, 6);
                            enc.setBuffer(self.ergo_attn_part_o_buf, 0, 7);
                            enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 8);
                            enc.setValue(sp_p, 9);
                        } else {
                            enc.setPipeline(ep.flash_attn_dec1_bf16_hm_nax.?);
                            enc.setBuffer(self.attn_q_buf, 0, 0);
                            enc.setRef(k_ref, 1);
                            enc.setRef(v_ref, 2);
                            enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                            enc.setBuffer(self.ergo_attn_part_o_buf, 0, 4);
                            enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 5);
                            enc.setValue(sp_p, 6);
                        }
                        enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = tg_sp, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        if (fuse_wo_rht) {
                            self.dispatchFitqFaMergeRht(&enc, self.p.fitq.?.fast.?, el.wo.fitq, 1, @intCast(c.num_heads), sp_p.split_k, h128_v);
                            fitq_pre_rotated = true;
                        } else {
                            enc.setPipeline(ep.flash_attn_merge_hm);
                            enc.setBuffer(self.ergo_attn_part_o_buf, 0, 0);
                            enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 1);
                            enc.setBuffer(self.act_buf, 0, 2);
                            enc.setValue(sp_p, 3);
                            enc.dispatchGroups(.{ .width = c.num_heads, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        }
                        enc.barrier();
                    } else {
                        const allow_fa_dv = (std.c.getenv("ERGO_NO_FA_DV") == null);
                        const use_ver_nax = (cur_rows >= 2) and allow_nax_sp and
                            (if (self.ergo_kv_q8) (ep.flash_attn_ver_i8_hm_nax_r8 != null) else (ep.flash_attn_ver_bf16_hm_nax != null));
                        const use_bf16_r10_dv = (!self.ergo_kv_q8) and use_ver_nax and allow_fa_dv and (cur_rows == 9 or cur_rows == 10) and (ep.flash_attn_ver_bf16_hm_nax_r10_dv != null);
                        const use_bf16_r16_dv = (!self.ergo_kv_q8) and use_ver_nax and allow_fa_dv and (cur_rows >= 11 and cur_rows <= 16) and (ep.flash_attn_ver_bf16_hm_nax_r16_dv != null);
                        // Wave-aligned split_k on 80-core M5 Ultra (r10_dv@>=32K: 8*60=480 TGs=6.00 waves; else 8*40=320 TGs=4.00 waves!)
                        const base_sp_k: u32 = if (eff_ctx >= 8192) 40 else if (eff_ctx >= 2048) 32 else if (eff_ctx >= 512) 16 else if (eff_ctx >= 256) fitqEnvU32("ERGO_FA_SPK_256", 8) else fitqEnvU32("ERGO_FA_SPK_SMALL", 4);
                        const sp_k: u32 = if (use_bf16_r10_dv and eff_ctx >= 32768) 60 else base_sp_k;
                        const sp_p = ErgoGlobalSplitParams{
                            .rows = cur_rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .max_ctx = self.max_context,
                            .split_k = sp_k,
                            .scale = global_scale,
                            .tree_base_pos = if (is_tree and meta_off == 0) self.pos else 0xFFFFFFFF,
                            .h128_v = h128_v,
                        };
                        if (use_ver_nax) {
                            if (self.ergo_kv_q8) {
                                const use_r16 = (cur_rows > 8) and (eff_ctx >= 32768) and (ep.flash_attn_ver_i8_hm_nax_r16 != null);
                                if (use_r16) {
                                    enc.setPipeline(ep.flash_attn_ver_i8_hm_nax_r16.?);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, q_i8_off, 0);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, q_sc_off, 1);
                                    enc.setRef(k_ref, 2);
                                    enc.setRef(v_ref, 3);
                                    enc.setRef(k_sc_ref, 4);
                                    enc.setRef(v_sc_ref, 5);
                                    enc.setBuffer(self.seq_lens_buf, meta_off, 6);
                                    enc.setBuffer(self.ergo_attn_part_o_buf, 0, 7);
                                    enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 8);
                                    enc.setValue(sp_p, 9);
                                    enc.setBuffer(self.tree_masks_buf, 0, 10);
                                    enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                } else {
                                    const nax_z: u32 = (cur_rows + 7) / 8;
                                    enc.setPipeline(ep.flash_attn_ver_i8_hm_nax_r8.?);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, q_i8_off, 0);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, q_sc_off, 1);
                                    enc.setRef(k_ref, 2);
                                    enc.setRef(v_ref, 3);
                                    enc.setRef(k_sc_ref, 4);
                                    enc.setRef(v_sc_ref, 5);
                                    enc.setBuffer(self.seq_lens_buf, meta_off, 6);
                                    enc.setBuffer(self.ergo_attn_part_o_buf, 0, 7);
                                    enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 8);
                                    enc.setValue(sp_p, 9);
                                    enc.setBuffer(self.tree_masks_buf, 0, 10);
                                    enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = nax_z }, .{ .width = 128, .height = 1, .depth = 1 });
                                }
                            } else if (use_bf16_r10_dv) {
                                enc.setPipeline(ep.flash_attn_ver_bf16_hm_nax_r10_dv.?);
                                enc.setBuffer(self.attn_q_buf, 0, 0);
                                enc.setRef(k_ref, 1);
                                enc.setRef(v_ref, 2);
                                enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                                enc.setBuffer(self.ergo_attn_part_o_buf, 0, 4);
                                enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 5);
                                enc.setValue(sp_p, 6);
                                enc.setBuffer(self.tree_masks_buf, 0, 7);
                                enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = 1 }, .{ .width = 160, .height = 1, .depth = 1 });
                            } else if (use_bf16_r16_dv) {
                                enc.setPipeline(ep.flash_attn_ver_bf16_hm_nax_r16_dv.?);
                                enc.setBuffer(self.attn_q_buf, 0, 0);
                                enc.setRef(k_ref, 1);
                                enc.setRef(v_ref, 2);
                                enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                                enc.setBuffer(self.ergo_attn_part_o_buf, 0, 4);
                                enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 5);
                                enc.setValue(sp_p, 6);
                                enc.setBuffer(self.tree_masks_buf, 0, 7);
                                enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            } else {
                                const nax_z: u32 = (cur_rows + 7) / 8;
                                enc.setPipeline(ep.flash_attn_ver_bf16_hm_nax.?);
                                enc.setBuffer(self.attn_q_buf, 0, 0);
                                enc.setRef(k_ref, 1);
                                enc.setRef(v_ref, 2);
                                enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                                enc.setBuffer(self.ergo_attn_part_o_buf, 0, 4);
                                enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 5);
                                enc.setValue(sp_p, 6);
                                enc.setBuffer(self.tree_masks_buf, 0, 7);
                                enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = nax_z }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                        } else {
                            const use_r4 = (cur_rows >= 2);
                            const z_grp: u32 = if (use_r4) (cur_rows + 3) / 4 else cur_rows;
                            if (self.ergo_kv_q8) {
                                enc.setPipeline(if (use_r4) ep.flash_attn_gqa8_split_hm_i8_r4 else ep.flash_attn_gqa8_split_hm_i8);
                                enc.setBuffer(self.attn_q_buf, 0, 0);
                                enc.setRef(k_ref, 1);
                                enc.setRef(v_ref, 2);
                                enc.setRef(k_sc_ref, 3);
                                enc.setRef(v_sc_ref, 4);
                                enc.setBuffer(self.seq_lens_buf, meta_off, 5);
                                enc.setBuffer(self.ergo_attn_part_o_buf, 0, 6);
                                enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 7);
                                enc.setValue(sp_p, 8);
                                enc.setBuffer(self.tree_masks_buf, 0, 9);
                            } else {
                                enc.setPipeline(if (use_r4) ep.flash_attn_gqa8_split_hm_bf16_r4 else ep.flash_attn_gqa8_split_hm_bf16);
                                enc.setBuffer(self.attn_q_buf, 0, 0);
                                enc.setRef(k_ref, 1);
                                enc.setRef(v_ref, 2);
                                enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                                enc.setBuffer(self.ergo_attn_part_o_buf, 0, 4);
                                enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 5);
                                enc.setValue(sp_p, 6);
                                enc.setBuffer(self.tree_masks_buf, 0, 7);
                            }
                            enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = sp_k, .depth = z_grp }, .{ .width = 256, .height = 1, .depth = 1 });
                        }
                        enc.barrier();

                        if (fuse_wo_rht) {
                            self.dispatchFitqFaMergeRht(&enc, self.p.fitq.?.fast.?, el.wo.fitq, cur_rows, @intCast(c.num_heads), sp_k, h128_v);
                            fitq_pre_rotated = true;
                        } else {
                            enc.setPipeline(ep.flash_attn_merge_hm);
                            enc.setBuffer(self.ergo_attn_part_o_buf, 0, 0);
                            enc.setBuffer(self.ergo_attn_part_ml_buf, 0, 1);
                            enc.setBuffer(self.act_buf, 0, 2);
                            enc.setValue(sp_p, 3);
                            enc.dispatchGroups(.{ .width = c.num_heads, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        }
                        enc.barrier();
                    }
                } else if (self.ergo_kv_q8 and ep.flash_attn_pp_i8_hm_nax_8h != null and c.head_dim == 128 and c.num_heads == 64 and c.num_kv_heads == 8 and std.c.getenv("ERGO_NO_FA_NAX") == null) {
                    const fa_fuse_i8 = (ep.flash_attn_pp_i8_hm_nax_8h_i8 != null) and (el.wo == .q8) and !el.wo.q8.per_row and self.wantQ8PrefillI8(cur_rows, el.wo.q8);
                    const pp_p = ErgoGlobalPrefillParams{
                        .rows = cur_rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .max_ctx = self.max_context,
                        .scale = global_scale,
                        .h128_v = h128_v,
                    };
                    if (fa_fuse_i8) {
                        const wo_sc_off: usize = (@as(usize, cur_rows) * el.wo.q8.k + 255) & ~@as(usize, 255);
                        enc.setPipeline(ep.flash_attn_pp_i8_hm_nax_8h_i8.?);
                        enc.setBuffer(self.ergo_moe_xrot_buf, q_i8_off, 0);
                        enc.setBuffer(self.ergo_moe_xrot_buf, q_sc_off, 1);
                        enc.setRef(k_ref, 2);
                        enc.setRef(v_ref, 3);
                        enc.setRef(k_sc_ref, 4);
                        enc.setRef(v_sc_ref, 5);
                        enc.setBuffer(self.seq_lens_buf, meta_off, 6);
                        enc.setBuffer(self.ergo_moe_xrot_buf, 0, 7);
                        enc.setValue(pp_p, 8);
                        enc.setBuffer(self.ergo_moe_xrot_buf, wo_sc_off, 9);
                        enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = (cur_rows + 15) / 16, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                        prequant_norm_i8 = true;
                    } else {
                        const fa_pso = if (h128_v == 0 and fitqEnvU32("ERGO_FA_DV", 1) != 0 and ep.flash_attn_pp_i8_hm_nax_8h_dv32 != null)
                            ep.flash_attn_pp_i8_hm_nax_8h_dv32.?
                        else
                            ep.flash_attn_pp_i8_hm_nax_8h.?;
                        enc.setPipeline(fa_pso);
                        enc.setBuffer(self.ergo_moe_xrot_buf, q_i8_off, 0);
                        enc.setBuffer(self.ergo_moe_xrot_buf, q_sc_off, 1);
                        enc.setRef(k_ref, 2);
                        enc.setRef(v_ref, 3);
                        enc.setRef(k_sc_ref, 4);
                        enc.setRef(v_sc_ref, 5);
                        enc.setBuffer(self.seq_lens_buf, meta_off, 6);
                        enc.setBuffer(self.act_buf, 0, 7);
                        enc.setValue(pp_p, 8);
                        enc.dispatchGroups(.{ .width = c.num_kv_heads, .height = (cur_rows + 15) / 16, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                } else if (!self.ergo_kv_q8 and ep.flash_attn_pp_bf16_hm_nax != null and c.head_dim == 128 and c.num_heads % 4 == 0 and (c.num_heads / c.num_kv_heads) % 4 == 0 and std.c.getenv("ERGO_NO_FA_NAX") == null) {
                    const fa_fuse_i8 = (ep.flash_attn_pp_bf16_hm_nax_i8 != null) and (el.wo == .q8) and !el.wo.q8.per_row and self.wantQ8PrefillI8(cur_rows, el.wo.q8);
                    const pp_p = ErgoGlobalPrefillParams{
                        .rows = cur_rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .max_ctx = self.max_context,
                        .scale = global_scale,
                        .h128_v = 0,
                    };
                    if (fa_fuse_i8) {
                        const wo_sc_off: usize = (@as(usize, cur_rows) * el.wo.q8.k + 255) & ~@as(usize, 255);
                        enc.setPipeline(ep.flash_attn_pp_bf16_hm_nax_i8.?);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                        enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                        enc.setValue(pp_p, 5);
                        enc.setBuffer(self.ergo_moe_xrot_buf, wo_sc_off, 6);
                        enc.dispatchGroups(.{ .width = c.num_heads / 4, .height = (cur_rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                        prequant_norm_i8 = true;
                    } else {
                        enc.setPipeline(ep.flash_attn_pp_bf16_hm_nax.?);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                        enc.setBuffer(self.act_buf, 0, 4);
                        enc.setValue(pp_p, 5);
                        enc.dispatchGroups(.{ .width = c.num_heads / 4, .height = (cur_rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                } else {
                    enc.setPipeline(ep.flash_attn_hm_bf16);
                    enc.setBuffer(self.attn_q_buf, 0, 0);
                    enc.setRef(k_ref, 1);
                    enc.setRef(v_ref, 2);
                    enc.setBuffer(self.seq_lens_buf, meta_off, 3);
                    enc.setBuffer(self.act_buf, 0, 4);
                    enc.setValue(ErgoGlobalSplitParams{
                        .rows = cur_rows,
                        .num_heads = @intCast(c.num_heads),
                        .num_kv_heads = @intCast(c.num_kv_heads),
                        .max_ctx = self.max_context,
                        .split_k = 1,
                        .scale = global_scale,
                    }, 5);
                    enc.dispatchGroups(.{ .width = c.num_heads, .height = cur_rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                }
            }

            const wo_emit_sq = (v10_par_b != 0) and fitq_fuse_rht and fitq_overlap_moe and (H == 8192) and (cur_rows <= 16) and
                fitqUseF16X(cur_rows) and el.is_moe and (el.wo == .fitq) and (el.fitq_moe != null) and
                (el.shared_up == .fitq and el.shared_down == .fitq) and
                (el.shared_up.fitq.rot_in == 1024 and el.shared_up.fitq.rot_out == 128 and el.shared_up.fitq.n == 8192 and el.shared_up.fitq.k == 8192) and
                (el.shared_down.fitq.rot_in == 1024 and el.shared_down.fitq.rot_out == 128 and el.shared_down.fitq.n == 8192 and el.shared_down.fitq.k == 8192) and
                (el.shared_up.fitq.sign_in != null and el.fitq_moe.?.up_sign_in != null and el.shared_up.fitq.sign_in.?.gpu_addr == el.fitq_moe.?.up_sign_in.?.gpu_addr);

            if (prequant_norm_i8) {
                self.dispatchQ8PreQuant(&enc, el.wo.q8, self.delta_buf.view(0), cur_rows, false, false);
                prequant_norm_i8 = false;
            } else if (fitq_pre_rotated and el.wo == .fitq) {
                self.dispatchFitqLinearExSq(&enc, self.act_buf.view(0), el.wo.fitq, self.delta_buf.view(0), cur_rows, false, false, true, if (wo_emit_sq) @as(usize, 40960) else null);
                fitq_pre_rotated = false;
            } else if (wo_emit_sq and el.wo == .fitq) {
                self.dispatchFitqLinearExSq(&enc, self.act_buf.view(0), el.wo.fitq, self.delta_buf.view(0), cur_rows, false, false, false, 40960);
                fitq_pre_rotated = false;
            } else {
                self.dispatchQk(&enc, self.act_buf.view(0), el.wo, self.sums_buf.view(0), self.delta_buf.view(0), cur_rows, 1);
                fitq_pre_rotated = false;
            }
            enc.barrier();

            // 2b. Fused Sublayer Boundary 1 (post_attention_norm -> spherical residual -> ffn_norm [+ fused INT8 / FITQ RHT!])
            const post_attn_i8 = (H == 8192) and (
                (!el.is_moe and el.dense_up == .q8 and self.wantQ8PrefillI8(cur_rows, el.dense_up.q8)) or
                (el.is_moe and cur_rows > 16 and el.shared_up == .q8 and self.wantQ8PrefillI8(cur_rows, el.shared_up.q8))
            );
            const post_attn_fitq_sign: ?BufferRef = if (fitq_fuse_rht and H == 8192 and cur_rows <= 16 and !post_attn_i8) blk: {
                if (!el.is_moe) {
                    break :blk if (el.dense_up == .fitq and el.dense_up.fitq.rot_in == 1024) el.dense_up.fitq.sign_in else null;
                }
                break :blk if (el.shared_up == .fitq and el.shared_up.fitq.rot_in == 1024) el.shared_up.fitq.sign_in else null;
            } else null;
            if (post_attn_i8) {
                const pa_sc_off: usize = (@as(usize, cur_rows) * H + 255) & ~@as(usize, 255);
                enc.setPipeline(ep.residual_norm_fast_i8);
                enc.setBuffer(self.delta_buf, 0, 0);
                enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                enc.setRef(el.post_attention_norm, 2);
                enc.setRef(el.post_attention_norm, 3);
                enc.setRef(el.post_attention_res_coefs, 4);
                enc.setRef(el.ffn_norm, 5);
                enc.setBuffer(self.ergo_res_buf, 0, 6);
                enc.setBuffer(self.normed_buf, 0, 7);
                enc.setValue(ErgoResidualNormParams{
                    .rows = cur_rows,
                    .hidden = H,
                    .has_shared = 0,
                    .has_next_norm = if (el.is_moe) (if (el.shared_up.q8.rht512) @as(u32, 5) else if (el.shared_up.q8.per_row) @as(u32, 3) else @as(u32, 1)) else (if (el.dense_up.q8.rht512) @as(u32, 6) else if (el.dense_up.q8.per_row) @as(u32, 4) else @as(u32, 2)),
                    .eps = c.rms_eps,
                }, 8);
                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 9);
                enc.setBuffer(self.ergo_moe_xrot_buf, pa_sc_off, 10);
                enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                prequant_norm_i8 = true;
            } else if (post_attn_fitq_sign) |fsign| {
                const ff = self.p.fitq.?.fast.?;
                if (wo_emit_sq and v10_par_b == 1) {
                    enc.setPipeline(ff.res_norm_rht_8tg_f16);
                    enc.setBuffer(self.delta_buf, 0, 0);
                    enc.setBuffer(self.fitq_sq_part_buf, 40960, 1);
                    enc.setRef(el.post_attention_norm, 2);
                    enc.setRef(el.post_attention_res_coefs, 3);
                    enc.setRef(el.ffn_norm, 4);
                    enc.setBuffer(self.ergo_res_buf, 0, 5);
                    enc.setBuffer(self.normed_buf, 0, 6);
                    enc.setRef(fsign, 7);
                    enc.setBuffer(self.fitq_x_bf16_buf, 0, 8);
                    enc.setBuffer(self.fitq_blk_sums_buf, 0, 9);
                    enc.setBuffer(self.fitq_sq_part_buf, 49152, 10);
                    enc.setValue(FitqResNormRhtParams{
                        .rows = cur_rows,
                        .hidden = H,
                        .has_shared = 0,
                        .has_next_norm = 1,
                        .eps = c.rms_eps,
                        .out_mode = 4,
                        .has_sign = 1,
                    }, 11);
                    enc.dispatchGroups(.{ .width = 8, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    fitq_pre_rotated = true;
                    fitq_pending_inv_r = true;
                } else if (wo_emit_sq and v10_par_b == 2) {
                    const b1_p = FitqResNormRhtParams{
                        .rows = cur_rows,
                        .hidden = H,
                        .has_shared = 0,
                        .has_next_norm = 1,
                        .eps = c.rms_eps,
                        .out_mode = 4,
                        .has_sign = 1,
                    };
                    enc.setPipeline(ff.res_update_8tg);
                    enc.setBuffer(self.delta_buf, 0, 0);
                    enc.setBuffer(self.fitq_sq_part_buf, 40960, 1);
                    enc.setRef(el.post_attention_norm, 2);
                    enc.setRef(el.post_attention_res_coefs, 3);
                    enc.setBuffer(self.ergo_res_buf, 0, 4);
                    enc.setBuffer(self.fitq_sq_part_buf, 49152, 5);
                    enc.setValue(b1_p, 6);
                    enc.dispatchGroups(.{ .width = 8, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(ff.norm_rht_8tg_f16);
                    enc.setBuffer(self.ergo_res_buf, 0, 0);
                    enc.setBuffer(self.fitq_sq_part_buf, 49152, 1);
                    enc.setRef(el.ffn_norm, 2);
                    enc.setBuffer(self.normed_buf, 0, 3);
                    enc.setRef(fsign, 4);
                    enc.setBuffer(self.fitq_x_bf16_buf, 0, 5);
                    enc.setBuffer(self.fitq_blk_sums_buf, 0, 6);
                    enc.setValue(b1_p, 7);
                    enc.dispatchGroups(.{ .width = 8, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    fitq_pre_rotated = true;
                    fitq_pending_inv_r = false;
                } else {
                    const v7_ctg_b1 = (fitqEnvU32("ERGO_FITQ_V7_CONTIG", 1) != 0);
                    const v7_bf16x_b1 = (fitqEnvU32("ERGO_FITQ_V7_BF16X", 1) != 0);
                    const bsk_bf16x_b1 = (fitqEnvU32("ERGO_FITQ_BSK_BF16X", 1) != 0);
                    const f16x_b1 = fitqUseF16X(cur_rows);
                    const want_both = !f16x_b1 and (cur_rows >= 2) and el.is_moe and fitq_overlap_moe and
                        !(v7_ctg_b1 and bsk_bf16x_b1) and
                        (el.fitq_moe != null) and (el.fitq_moe.?.up_sign_in != null) and
                        (fsign.gpu_addr == el.fitq_moe.?.up_sign_in.?.gpu_addr);
                    const out_mode: u32 = if (f16x_b1) 4 else if (cur_rows == 1) (if (v7_bf16x_b1) @as(u32, 1) else @as(u32, 0)) else if (want_both) 2 else 1;
                    enc.setPipeline(ff.res_norm_rht);
                    enc.setBuffer(self.delta_buf, 0, 0);
                    enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                    enc.setRef(el.post_attention_norm, 2);
                    enc.setRef(el.post_attention_norm, 3);
                    enc.setRef(el.post_attention_res_coefs, 4);
                    enc.setRef(el.ffn_norm, 5);
                    enc.setBuffer(self.ergo_res_buf, 0, 6);
                    enc.setBuffer(self.normed_buf, 0, 7);
                    enc.setValue(FitqResNormRhtParams{
                        .rows = cur_rows,
                        .hidden = H,
                        .has_shared = 0,
                        .has_next_norm = 1,
                        .eps = c.rms_eps,
                        .out_mode = out_mode,
                        .has_sign = 1,
                    }, 8);
                    enc.setRef(fsign, 9);
                    enc.setBuffer(self.fitq_x_f32_buf, 0, 10);
                    enc.setBuffer(self.fitq_x_bf16_buf, 0, 11);
                    enc.setBuffer(self.fitq_blk_sums_buf, 0, 12);
                    enc.setBuffer(self.fitq_x_blk_sums_bf16_buf, 0, 13);
                    enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                    fitq_pre_rotated = true;
                }
            } else if (H == 8192) {
                enc.setPipeline(ep.residual_norm_fast);
                enc.setBuffer(self.delta_buf, 0, 0);
                enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                enc.setRef(el.post_attention_norm, 2);
                enc.setRef(el.post_attention_norm, 3);
                enc.setRef(el.post_attention_res_coefs, 4);
                enc.setRef(el.ffn_norm, 5);
                enc.setBuffer(self.ergo_res_buf, 0, 6);
                enc.setBuffer(self.normed_buf, 0, 7);
                enc.setValue(ErgoResidualNormParams{
                    .rows = cur_rows,
                    .hidden = H,
                    .has_shared = 0,
                    .has_next_norm = 1,
                    .eps = c.rms_eps,
                }, 8);
                enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(ep.residual_norm);
                enc.setBuffer(self.delta_buf, 0, 0);
                enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                enc.setRef(el.post_attention_norm, 2);
                enc.setRef(el.post_attention_norm, 3);
                enc.setRef(el.post_attention_residual_scale, 4);
                enc.setRef(el.ffn_norm, 5);
                enc.setBuffer(self.ergo_res_buf, 0, 6);
                enc.setBuffer(self.normed_buf, 0, 7);
                enc.setValue(ErgoResidualNormParams{
                    .rows = cur_rows,
                    .hidden = H,
                    .has_shared = 0,
                    .has_next_norm = 1,
                    .eps = c.rms_eps,
                }, 8);
                enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            enc.barrier();

            // 2c. Feed-Forward (L00 Dense ReLU^2 or L01..L63 TFQ5/FITQ 2-proj MoE + Shared Expert)
            var fuse_wsum_into_res: bool = false;
            var fuse_wsum_f32_into_res: bool = false;
            var fitq_use_sq_part: bool = false;
            var fitq_have_sq_sh: bool = false;
            if (!el.is_moe) {
                if (el.dense_up == .q8) {
                    if (prequant_norm_i8) {
                        self.dispatchQ8PreQuant(&enc, el.dense_up.q8, self.proj_big_buf.view(0), cur_rows, false, true);
                        prequant_norm_i8 = false;
                    } else {
                        self.dispatchQ8(&enc, self.normed_buf.view(0), el.dense_up.q8, self.proj_big_buf.view(0), cur_rows, false, true);
                    }
                    enc.barrier();
                } else if (el.dense_up == .fitq) {
                    self.dispatchFitqLinearEx(&enc, self.normed_buf.view(0), el.dense_up.fitq, self.proj_big_buf.view(0), cur_rows, false, true, fitq_pre_rotated);
                    fitq_pre_rotated = false;
                    enc.barrier();
                } else {
                    self.dispatchQk(&enc, self.normed_buf.view(0), el.dense_up, self.sums_buf.view(0), self.proj_big_buf.view(0), cur_rows, 1);
                    enc.barrier();
                    const cnt: u32 = cur_rows * @as(u32, @intCast(c.first_dense_intermediate_size));
                    enc.setPipeline(ep.relu2);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setValue(cnt, 2);
                    enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                }

                if (cur_rows == 1 and el.dense_down == .q8 and el.dense_down.q8.tiled_codes != null and el.dense_down.q8.tiled_scales != null) {
                    const qm = el.dense_down.q8;
                    const sp_sk: u32 = if (std.c.getenv("ERGO_SPARSE_SK")) |v| @min(@as(u32, 32), @max(@as(u32, 1), std.fmt.parseInt(u32, std.mem.span(v), 10) catch 16)) else 16;
                    const spp = ErgoSparseQ8Params{ .n = qm.n, .k = qm.k, .split_k = sp_sk, .add_res = 0 };
                    enc.setPipeline(ep.compact_x_g32_r1);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setBuffer(self.ergo_sparse_meta_buf, 0, 1);
                    enc.setBuffer(self.ergo_sparse_meta_buf, 4096, 2);
                    enc.setBuffer(self.ergo_sparse_meta_buf, 36864, 3);
                    enc.setValue(spp, 4);
                    enc.dispatchGroups(.{ .width = qm.k / 32, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    enc.barrier();
                    enc.setPipeline(ep.q8_sparse_tiled_u4_r1);
                    enc.setRef(qm.tiled_codes.?, 0);
                    enc.setRef(qm.tiled_scales.?, 1);
                    enc.setBuffer(self.ergo_sparse_meta_buf, 0, 2);
                    enc.setBuffer(self.ergo_sparse_meta_buf, 4096, 3);
                    enc.setBuffer(self.ergo_sparse_meta_buf, 36864, 4);
                    enc.setBuffer(self.ergo_sparse_part_buf, 0, 5);
                    enc.setValue(spp, 6);
                    enc.dispatchGroups(.{ .width = qm.n / 512, .height = sp_sk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                    enc.setPipeline(ep.q8_sparse_reduce_bf16);
                    enc.setBuffer(self.ergo_sparse_part_buf, 0, 0);
                    enc.setBuffer(self.delta_buf, 0, 1);
                    enc.setValue(spp, 2);
                    enc.dispatchGroups(.{ .width = qm.n / 1024, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                } else {
                    self.dispatchQk(&enc, self.proj_big_buf.view(0), el.dense_down, self.sums_buf.view(0), self.delta_buf.view(0), cur_rows, 1);
                }
                enc.barrier();
            } else {
                const rp = ErgoRouterParams{
                    .rows = cur_rows,
                    .hidden = H,
                    .n_experts = @intCast(c.n_routed_experts),
                    .top_k = @intCast(c.num_experts_per_tok),
                    .has_bias = 1,
                    .routed_scaling_factor = c.routed_scaling_factor,
                };
                const can_fitq_overlap: bool = blk_ov: {
                    if (!fitq_overlap_moe or cur_rows > 16 or H != 8192) break :blk_ov false;
                    if (c.n_routed_experts != 256 or c.num_experts_per_tok > 16) break :blk_ov false;
                    if (el.shared_up != .fitq or el.shared_down != .fitq) break :blk_ov false;
                    const fl_ov = el.fitq_moe orelse break :blk_ov false;
                    const su = el.shared_up.fitq;
                    const sd = el.shared_down.fitq;
                    if (su.rot_in != 1024 or su.rot_out != 128 or su.n != 8192 or su.k != 8192) break :blk_ov false;
                    if (sd.rot_in != 1024 or sd.rot_out != 128 or sd.n != 8192 or sd.k != 8192) break :blk_ov false;
                    if (!su.is_plain8 and (su.code_id < 2 or su.code_id > 6)) break :blk_ov false;
                    if (!sd.is_plain8 and (sd.code_id < 2 or sd.code_id > 6)) break :blk_ov false;
                    if (fl_ov.up_rot_in != 1024 or fl_ov.up_rot_out != 128 or fl_ov.down_rot_in != 1024 or fl_ov.down_rot_out != 128) break :blk_ov false;
                    if ((fl_ov.moe_inter & 1023) != 0) break :blk_ov false;
                    if (su.sign_in == null or fl_ov.up_sign_in == null) break :blk_ov false;
                    break :blk_ov (su.sign_in.?.gpu_addr == fl_ov.up_sign_in.?.gpu_addr);
                };

                if (can_fitq_overlap) {
                    // v7 Overlapped 6-Wave Contiguous FITQ MoE + Shared Pipeline (ZERO duplicate RHT_in, ZERO expert_inv_rms!)
                    const ff = self.p.fitq.?.fast.?;
                    const dummy = self.w.fitq_store.?.dummyRef();
                    const fl = el.fitq_moe.?;
                    const su = el.shared_up.fitq;
                    const sd = el.shared_down.fitq;
                    const top_k: u32 = @intCast(c.num_experts_per_tok);
                    const inter: u32 = fl.moe_inter;
                    const total_slots: u32 = cur_rows * top_k;
                    const tstride = self.fitq_task_stride;
                    const v7_ctg = (fitqEnvU32("ERGO_FITQ_V7_CONTIG", 1) != 0);
                    const v7_bf16x = (fitqEnvU32("ERGO_FITQ_V7_BF16X", 1) != 0);
                    const bsk_bf16x = (fitqEnvU32("ERGO_FITQ_BSK_BF16X", 1) != 0);
                    const v8_moe_any = fitqEnvU32("ERGO_FITQ_V8_MOE_ANY", 1);
                    const v8_t3_smem = (fitqEnvU32("ERGO_FITQ_V8_T3_SMEM", 0) != 0);
                    const f16x = fitqUseF16X(cur_rows);
                    const want_both_up = !f16x and (cur_rows >= 2) and !(v7_ctg and bsk_bf16x);
                    const use_bf16_dn = v7_ctg and (if (cur_rows == 1) v7_bf16x else bsk_bf16x);

                    // Step 0 (only if Sublayer Boundary 1 didn't fuse RHT_in)
                    if (!fitq_pre_rotated) {
                        if (f16x) {
                            enc.setPipeline(ff.rht_in_f16);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(su.sign_in.?, 1);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = cur_rows, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                        } else if (cur_rows == 1) {
                            enc.setPipeline(if (v7_bf16x) ff.rht_in_bf16 else ff.rht_in_f32);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(su.sign_in.?, 1);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = 1, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                        } else if (!want_both_up) {
                            enc.setPipeline(ff.rht_in_bf16);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(su.sign_in.?, 1);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = cur_rows, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                        } else {
                            enc.setPipeline(ff.rht_in_both);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(su.sign_in.?, 1);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = cur_rows, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                            enc.setBuffer(self.fitq_x_blk_sums_bf16_buf, 0, 6);
                        }
                        enc.dispatchGroups(.{ .width = H / 1024, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                    fitq_pre_rotated = false;

                    // Wave 1 (Parallel): router_logits[_1] + shared_up matmul -> fitq_sh_part_buf
                    if (fitq_pending_inv_r) {
                        const rp_invr = FitqRouterInvRParams{
                            .rows = cur_rows,
                            .hidden = H,
                            .n_experts = @intCast(c.n_routed_experts),
                            .top_k = @intCast(c.num_experts_per_tok),
                            .has_bias = 1,
                            .routed_scaling_factor = c.routed_scaling_factor,
                            .eps = c.rms_eps,
                        };
                        if (cur_rows == 1) {
                            enc.setPipeline(ff.router_logits_1_invr);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(el.gate_kernel_t, 1);
                            enc.setRef(el.router_bias, 2);
                            enc.setBuffer(self.ergo_router_probs_buf, 0, 3);
                            enc.setBuffer(self.ergo_router_scores_buf, 0, 4);
                            enc.setValue(rp_invr, 5);
                            enc.setBuffer(self.fitq_sq_part_buf, 49152, 6);
                            enc.dispatchGroups(.{ .width = c.n_routed_experts, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        } else {
                            enc.setPipeline(ff.router_logits_invr);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(el.gate_kernel_t, 1);
                            enc.setRef(el.router_bias, 2);
                            enc.setBuffer(self.ergo_router_probs_buf, 0, 3);
                            enc.setBuffer(self.ergo_router_scores_buf, 0, 4);
                            enc.setValue(rp_invr, 5);
                            enc.setBuffer(self.fitq_sq_part_buf, 49152, 6);
                            enc.dispatchGroups(.{ .width = (c.n_routed_experts + 7) / 8, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        }
                    } else if (cur_rows == 1) {
                        enc.setPipeline(ep.router_logits_1);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(el.gate_kernel_t, 1);
                        enc.setRef(el.router_bias, 2);
                        enc.setBuffer(self.ergo_router_probs_buf, 0, 3);
                        enc.setBuffer(self.ergo_router_scores_buf, 0, 4);
                        enc.setValue(rp, 5);
                        enc.dispatchGroups(.{ .width = c.n_routed_experts, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    } else {
                        enc.setPipeline(ep.router_logits);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(el.gate_kernel_t, 1);
                        enc.setRef(el.router_bias, 2);
                        enc.setBuffer(self.ergo_router_probs_buf, 0, 3);
                        enc.setBuffer(self.ergo_router_scores_buf, 0, 4);
                        enc.setValue(rp, 5);
                        enc.dispatchGroups(.{ .width = (c.n_routed_experts + 7) / 8, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    }
                    const su_sk = self.dispatchFitqSharedMatmul(&enc, ff, su, self.fitq_x_f32_buf, self.fitq_x_bf16_buf, cur_rows);
                    enc.barrier();

                    const def_sk_up: u32 = if (v7_ctg) 2 else 16;
                    const def_bsk_up: u32 = if (v7_ctg) 2 else 8;
                    const def_sk_dn: u32 = if (v7_ctg) 4 else 8;
                    const def_bsk_dn: u32 = if (v7_ctg) 2 else 4;
                    const raw_sk_up = fitqEnvU32("ERGO_FITQ_SK_UP", def_sk_up);
                    const sk_up: u32 = if (cur_rows == 1)
                        (if (raw_sk_up >= 1 and raw_sk_up <= 16 and ((H >> 4) % raw_sk_up) == 0) raw_sk_up else def_sk_up)
                    else blk_bu: {
                        const b = fitqEnvU32("ERGO_FITQ_BSK_UP", def_bsk_up);
                        break :blk_bu if (b >= 1 and b <= 16 and ((H >> 4) % b) == 0) b else def_bsk_up;
                    };
                    const raw_sk_dn = fitqEnvU32("ERGO_FITQ_SK_DN", def_sk_dn);
                    const sk_dn: u32 = if (cur_rows == 1)
                        (if (raw_sk_dn >= 1 and raw_sk_dn <= 16 and ((inter >> 4) % raw_sk_dn) == 0) raw_sk_dn else def_sk_dn)
                    else blk_bd: {
                        const b = fitqEnvU32("ERGO_FITQ_BSK_DN", def_bsk_dn);
                        break :blk_bd if (b >= 1 and b <= 8 and ((inter >> 4) % b) == 0) b else def_bsk_dn;
                    };

                    // Wave 2 (Parallel): router_topk[_bucket_dual] + fused shared_up_post_rht -> fitq_sh_x_{f32,bf16}
                    if (cur_rows == 1) {
                        enc.setPipeline(ep.router_topk_256);
                        enc.setBuffer(self.ergo_router_probs_buf, 0, 0);
                        enc.setBuffer(self.ergo_router_scores_buf, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_weights_buf, 0, 3);
                        enc.setValue(rp, 4);
                        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    } else {
                        enc.setPipeline(ff.router_topk_bucket_dual);
                        enc.setBuffer(self.ergo_router_probs_buf, 0, 0);
                        enc.setBuffer(self.ergo_router_scores_buf, 0, 1);
                        enc.setBuffer(fl.up_descs, 0, 2);
                        enc.setBuffer(fl.down_descs, 0, 3);
                        enc.setBuffer(self.moe_inds_buf, 0, 4);
                        enc.setBuffer(self.moe_weights_buf, 0, 5);
                        enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 6);
                        enc.setBuffer(self.ergo_bkt_off_buf, 0, 7);
                        enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                        const use_cm16 = f16x and cur_rows >= 9 and (fitqEnvU32("ERGO_FITQ_CM16", 0) != 0);
                        enc.setValue(FitqRouterBucketParams{
                            .rows = cur_rows,
                            .top_k = top_k,
                            .n_experts = 256,
                            .chunk_m = if (use_cm16) 16 else 8,
                            .task_stride = tstride,
                            .routed_scaling_factor = c.routed_scaling_factor,
                            .up_x_grid = if (v7_ctg) inter else inter / 128,
                            .up_z_grid = sk_up,
                            .dn_x_grid = if (v7_ctg) H else H / 128,
                            .dn_z_grid = sk_dn,
                            .ctg_mode = if (v7_ctg) 1 else 0,
                        }, 9);
                        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    }
                    if (f16x and (v10_fast_rht or fitq_pending_inv_r)) {
                        enc.setPipeline(ff.shared_up_post_rht_f16_v10);
                        enc.setBuffer(self.fitq_sh_part_buf, 0, 0);
                        enc.setRef(su.s_row, 1);
                        enc.setRef(su.out_signs orelse dummy, 2);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                        enc.setRef(sd.sign_in orelse dummy, 4);
                        enc.setBuffer(self.fitq_sh_x_bf16_buf, 0, 5);
                        enc.setBuffer(self.fitq_sh_blk_sums_buf, 0, 6);
                        enc.setBuffer(self.fitq_sq_part_buf, 49152, 7);
                        enc.setValue(FitqSharedUpPostV10Params{
                            .rows = cur_rows,
                            .n = su.n,
                            .k = su.k,
                            .split_k = su_sk,
                            .code_id = if (su.is_plain8) (if (cur_rows == 1 and su_sk == 1) @as(u32, 8) else @as(u32, 7)) else su.code_id,
                            .unit = if (su.is_plain8) 1.0 else su.unit,
                            .has_out_sign = if (su.out_signs != null) 1 else 0,
                            .has_dn_sign = if (sd.sign_in != null) 1 else 0,
                            .use_inv_r = if (fitq_pending_inv_r) 1 else 0,
                            .eps = c.rms_eps,
                        }, 8);
                    } else {
                        enc.setPipeline(if (f16x) ff.shared_up_post_rht_f16 else if (cur_rows > 1 or v7_bf16x) ff.shared_up_post_rht_bf16 else ff.shared_up_post_rht_f32);
                        enc.setBuffer(self.fitq_sh_part_buf, 0, 0);
                        enc.setRef(su.s_row, 1);
                        enc.setRef(su.out_signs orelse dummy, 2);
                        enc.setBuffer(if (want_both_up) self.fitq_x_blk_sums_bf16_buf else self.fitq_blk_sums_buf, 0, 3);
                        enc.setRef(sd.sign_in orelse dummy, 4);
                        enc.setBuffer(self.fitq_sh_x_f32_buf, 0, 5);
                        enc.setBuffer(self.fitq_sh_x_bf16_buf, 0, 6);
                        enc.setBuffer(self.fitq_sh_blk_sums_buf, 0, 7);
                        enc.setValue(FitqSharedUpPostParams{
                            .rows = cur_rows,
                            .n = su.n,
                            .k = su.k,
                            .split_k = su_sk,
                            .code_id = if (su.is_plain8) (if (cur_rows == 1 and su_sk == 1) @as(u32, 8) else @as(u32, 7)) else su.code_id,
                            .unit = if (su.is_plain8) 1.0 else su.unit,
                            .has_out_sign = if (su.out_signs != null) 1 else 0,
                            .has_dn_sign = if (sd.sign_in != null) 1 else 0,
                        }, 8);
                    }
                    enc.dispatchGroups(.{ .width = su.n / 1024, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    // Wave 3 (Parallel!): routed_up + shared_down matmul (170 MB DRAM streaming wave!)
                    const up_p = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = inter, .k = H, .split_k = sk_up, .shared_x = 1, .eps = c.rms_eps, .task_stride = tstride };
                    const max_t: u32 = @min(tstride, @min(total_slots, @as(u32, @intCast(c.n_routed_experts))));
                    const up_use_any = (cur_rows == 1) and (f16x or (v7_ctg and ((v8_moe_any == 1) or (v8_moe_any == 2 and @popCount(fl.up_code_mask) > 1))));
                    if (up_use_any) {
                        if (f16x) {
                            enc.setPipeline(if (fitqEnvU32("ERGO_FITQ_V11_T3_COAL", 0) != 0) ff.moe_r1_ctg_any_f16_v11 else ff.moe_r1_ctg_any_f16);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setBuffer(fl.up_descs, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 4);
                            enc.setValue(up_p, 5);
                        } else {
                            enc.setPipeline(if (v7_bf16x) ff.moe_r1_ctg_any_bf16 else ff.moe_r1_ctg_any_f32);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setBuffer(fl.up_descs, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 3);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 4);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 5);
                            enc.setValue(up_p, 6);
                        }
                        enc.dispatchGroups(.{ .width = inter / 32, .height = sk_up, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                    } else for (0..4) |qi| {
                        if ((fl.up_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                        if (cur_rows == 1) {
                            if (v7_ctg and v8_t3_smem and qi == 0) {
                                enc.setPipeline(if (v7_bf16x) ff.moe_r1_smem_t3_bf16 else ff.moe_r1_smem_t3_f32);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.fitq_x_f32_buf, 0, 3);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 4);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 5);
                                enc.setValue(up_p, 6);
                                enc.dispatchGroups(.{ .width = inter / 16, .height = sk_up, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                            } else if (v7_ctg) {
                                enc.setPipeline(if (v7_bf16x) ff.moe_r1_ctg_bf16[qi] else ff.moe_r1_ctg_f32[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.fitq_x_f32_buf, 0, 3);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 4);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 5);
                                enc.setValue(up_p, 6);
                                enc.dispatchGroups(.{ .width = inter / fitqCtgDivN(@intCast(qi + 2)), .height = sk_up, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                            } else {
                                enc.setPipeline(ff.moe_r1[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.fitq_x_f32_buf, 0, 3);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 4);
                                enc.setValue(up_p, 5);
                                enc.dispatchGroups(.{ .width = inter / 128, .height = sk_up, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                        } else {
                            if (f16x) {
                                const use_cm16_up = (cur_rows >= 9) and (fitqEnvU32("ERGO_FITQ_CM16", 0) != 0);
                                enc.setPipeline(if (use_cm16_up) ff.moe_bsk_ctg_f16_cm16_up[qi] else ff.moe_bsk_ctg_f16_up[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                enc.setValue(up_p, 7);
                                if (fitq_use_indirect) {
                                    enc.dispatchGroupsIndirect(self.ergo_bkt_cnt_buf, 64 + qi * 16, .{ .width = 128, .height = 1, .depth = 1 });
                                } else {
                                    enc.dispatchGroups(.{ .width = inter / fitqCtgDivN(@intCast(qi + 2)), .height = max_t, .depth = sk_up }, .{ .width = 128, .height = 1, .depth = 1 });
                                }
                            } else if (v7_ctg) {
                                enc.setPipeline(if (bsk_bf16x) ff.moe_bsk_ctg_bf16_up[qi] else ff.moe_bsk_ctg_f32_up[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 4);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 5);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 6);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 7);
                                enc.setValue(up_p, 8);
                                if (fitq_use_indirect) {
                                    enc.dispatchGroupsIndirect(self.ergo_bkt_cnt_buf, 64 + qi * 16, .{ .width = 128, .height = 1, .depth = 1 });
                                } else {
                                    enc.dispatchGroups(.{ .width = inter / fitqCtgDivN(@intCast(qi + 2)), .height = max_t, .depth = sk_up }, .{ .width = 128, .height = 1, .depth = 1 });
                                }
                            } else {
                                enc.setPipeline(ff.moe_bsk_up[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                enc.setValue(up_p, 7);
                                if (fitq_use_indirect) {
                                    enc.dispatchGroupsIndirect(self.ergo_bkt_cnt_buf, 64 + qi * 16, .{ .width = 128, .height = 1, .depth = 1 });
                                } else {
                                    enc.dispatchGroups(.{ .width = inter / 128, .height = max_t, .depth = sk_up }, .{ .width = 128, .height = 1, .depth = 1 });
                                }
                            }
                        }
                    }
                    const sd_sk = self.dispatchFitqSharedMatmul(&enc, ff, sd, self.fitq_sh_x_f32_buf, self.fitq_sh_x_bf16_buf, cur_rows);
                    enc.barrier();

                    // Wave 4 (Parallel!): moe_up_post_{f16_v10,f16,bf16,f32} + shared_down reduce/rht[_sq] -> moe_shared_out_buf!
                    if (f16x and (v10_fast_rht or fitq_pending_inv_r)) {
                        var up_p_v10 = up_p;
                        if (fitq_pending_inv_r) up_p_v10.shared_x = 3;
                        enc.setPipeline(ff.moe_up_post_f16_v10);
                        enc.setRef(fl.layer_buf, 0);
                        enc.setRef(fl.signs_buf, 1);
                        enc.setBuffer(fl.up_descs, 0, 2);
                        enc.setBuffer(fl.down_descs, 0, 3);
                        enc.setBuffer(self.moe_inds_buf, 0, 4);
                        enc.setBuffer(self.ergo_moe_part_buf, 0, 5);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 6);
                        enc.setBuffer(self.moe_act_buf, 0, 7);
                        enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 8);
                        enc.setBuffer(self.fitq_sq_part_buf, 49152, 9);
                        enc.setValue(up_p_v10, 10);
                    } else {
                        enc.setPipeline(if (f16x) ff.moe_up_post_f16 else if (use_bf16_dn) ff.moe_up_post_bf16 else ff.moe_up_post_f32);
                        enc.setRef(fl.layer_buf, 0);
                        enc.setRef(fl.signs_buf, 1);
                        enc.setBuffer(fl.up_descs, 0, 2);
                        enc.setBuffer(fl.down_descs, 0, 3);
                        enc.setBuffer(self.moe_inds_buf, 0, 4);
                        enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                        enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 7);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 8);
                        enc.setBuffer(self.moe_act_buf, 0, 9);
                        enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 10);
                        enc.setValue(up_p, 11);
                    }
                    fitq_pending_inv_r = false;
                    enc.dispatchGroups(.{ .width = inter / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                    const sh_emit_sq = (v10_par_b != 0) and f16x and (H == 8192) and (cur_rows <= 16);
                    if (sd.is_plain8 and cur_rows == 1 and sd_sk == 1) {
                        if (sh_emit_sq) {
                            enc.setPipeline(ff.rht_out_128_bf16_sq);
                            enc.setBuffer(self.fitq_sh_part_buf, 0, 0);
                            enc.setRef(sd.out_signs orelse dummy, 1);
                            enc.setBuffer(self.moe_shared_out_buf, 0, 2);
                            enc.setValue(FitqFastRhtParams{ .rows = 1, .dim = sd.n, .has_sign = if (sd.out_signs != null) 1 else 0, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 7, .unit = 1.0 }, 3);
                            enc.setBuffer(self.fitq_sq_part_buf, 32768, 4);
                            fitq_have_sq_sh = true;
                        } else {
                            enc.setPipeline(ff.rht_out_128_bf16);
                            enc.setBuffer(self.fitq_sh_part_buf, 0, 0);
                            enc.setRef(sd.out_signs orelse dummy, 1);
                            enc.setBuffer(self.moe_shared_out_buf, 0, 2);
                            enc.setValue(FitqFastRhtParams{ .rows = 1, .dim = sd.n, .has_sign = if (sd.out_signs != null) 1 else 0, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 7, .unit = 1.0 }, 3);
                        }
                        enc.dispatchGroups(.{ .width = sd.n / 128, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    } else {
                        if (sh_emit_sq) {
                            enc.setPipeline(ff.dense_reduce_rht_sq);
                            enc.setBuffer(self.fitq_sh_part_buf, 0, 0);
                            enc.setRef(sd.s_row, 1);
                            enc.setRef(sd.out_signs orelse dummy, 2);
                            enc.setBuffer(self.fitq_sh_blk_sums_buf, 0, 3);
                            enc.setBuffer(self.moe_shared_out_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = sd.k >> 10, .dim = sd.n, .has_sign = if (sd.out_signs != null) 1 else 0, .apply_relu2 = 0, .add_res = 0, .split_k = sd_sk, .code_id = if (sd.is_plain8) 7 else sd.code_id, .unit = if (sd.is_plain8) 1.0 else sd.unit }, 5);
                            enc.setBuffer(self.fitq_sq_part_buf, 32768, 6);
                            fitq_have_sq_sh = true;
                        } else {
                            enc.setPipeline(ff.dense_reduce_rht);
                            enc.setBuffer(self.fitq_sh_part_buf, 0, 0);
                            enc.setRef(sd.s_row, 1);
                            enc.setRef(sd.out_signs orelse dummy, 2);
                            enc.setBuffer(self.fitq_sh_blk_sums_buf, 0, 3);
                            enc.setBuffer(self.moe_shared_out_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = sd.k >> 10, .dim = sd.n, .has_sign = if (sd.out_signs != null) 1 else 0, .apply_relu2 = 0, .add_res = 0, .split_k = sd_sk, .code_id = if (sd.is_plain8) 7 else sd.code_id, .unit = if (sd.is_plain8) 1.0 else sd.unit }, 5);
                        }
                        enc.dispatchGroups(.{ .width = sd.n / 128, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                    }
                    enc.barrier();

                    // Wave 5 (+ optional Wave 6): routed_down [contiguous or legacy split-K + reduce_sq]
                    const dn_p = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = H, .k = inter, .split_k = sk_dn, .shared_x = 0, .eps = c.rms_eps, .task_stride = tstride };
                    if (cur_rows == 1 and sk_dn == 1 and !v7_ctg and !f16x) {
                        for (0..4) |qi| {
                            if ((fl.down_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                            enc.setPipeline(ff.moe_r1_down_fused[qi]);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setBuffer(fl.down_descs, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
                            enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 4);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                            enc.setBuffer(self.fitq_sq_part_buf, 0, 6);
                            enc.setValue(dn_p, 7);
                            enc.dispatchGroups(.{ .width = H / 128, .height = top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        }
                        enc.barrier();
                    } else {
                        const dn_use_any = (cur_rows == 1) and (f16x or (v7_ctg and ((v8_moe_any == 1) or (v8_moe_any == 2 and @popCount(fl.down_code_mask) > 1))));
                        if (dn_use_any) {
                            if (f16x) {
                                enc.setPipeline(if (fitqEnvU32("ERGO_FITQ_V11_T3_COAL", 0) != 0) ff.moe_r1_ctg_any_f16_v11 else ff.moe_r1_ctg_any_f16);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.down_descs, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.moe_act_buf, 0, 3);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 4);
                                enc.setValue(dn_p, 5);
                            } else {
                                enc.setPipeline(if (v7_bf16x) ff.moe_r1_ctg_any_bf16 else ff.moe_r1_ctg_any_f32);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.down_descs, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
                                enc.setBuffer(self.moe_act_buf, 0, 4);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 5);
                                enc.setValue(dn_p, 6);
                            }
                            enc.dispatchGroups(.{ .width = H / 32, .height = sk_dn, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                        } else for (0..4) |qi| {
                            if ((fl.down_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                            if (cur_rows == 1) {
                                if (v7_ctg and v8_t3_smem and qi == 0) {
                                    enc.setPipeline(if (v7_bf16x) ff.moe_r1_smem_t3_bf16 else ff.moe_r1_smem_t3_f32);
                                    enc.setRef(fl.layer_buf, 0);
                                    enc.setBuffer(fl.down_descs, 0, 1);
                                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                                    enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
                                    enc.setBuffer(self.moe_act_buf, 0, 4);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 5);
                                    enc.setValue(dn_p, 6);
                                    enc.dispatchGroups(.{ .width = H / 16, .height = sk_dn, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                                } else if (v7_ctg) {
                                    enc.setPipeline(if (v7_bf16x) ff.moe_r1_ctg_bf16[qi] else ff.moe_r1_ctg_f32[qi]);
                                    enc.setRef(fl.layer_buf, 0);
                                    enc.setBuffer(fl.down_descs, 0, 1);
                                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                                    enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
                                    enc.setBuffer(self.moe_act_buf, 0, 4);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 5);
                                    enc.setValue(dn_p, 6);
                                    enc.dispatchGroups(.{ .width = H / fitqCtgDivN(@intCast(qi + 2)), .height = sk_dn, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                                } else {
                                    enc.setPipeline(ff.moe_r1[qi]);
                                    enc.setRef(fl.layer_buf, 0);
                                    enc.setBuffer(fl.down_descs, 0, 1);
                                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                                    enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 4);
                                    enc.setValue(dn_p, 5);
                                    enc.dispatchGroups(.{ .width = H / 128, .height = sk_dn, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                                }
                            } else {
                                if (f16x) {
                                    const use_cm16_dn = (cur_rows >= 9) and (fitqEnvU32("ERGO_FITQ_CM16", 0) != 0);
                                    enc.setPipeline(if (use_cm16_dn) ff.moe_bsk_ctg_f16_cm16_down[qi] else ff.moe_bsk_ctg_f16_down[qi]);
                                    enc.setRef(fl.layer_buf, 0);
                                    enc.setBuffer(fl.down_descs, 0, 1);
                                    enc.setBuffer(self.moe_act_buf, 0, 2);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                    enc.setValue(dn_p, 7);
                                    if (fitq_use_indirect) {
                                        enc.dispatchGroupsIndirect(self.ergo_bkt_cnt_buf, 64 + (4 + qi) * 16, .{ .width = 128, .height = 1, .depth = 1 });
                                    } else {
                                        enc.dispatchGroups(.{ .width = H / fitqCtgDivN(@intCast(qi + 2)), .height = max_t, .depth = sk_dn }, .{ .width = 128, .height = 1, .depth = 1 });
                                    }
                                } else if (v7_ctg) {
                                    enc.setPipeline(if (bsk_bf16x) ff.moe_bsk_ctg_bf16_down[qi] else ff.moe_bsk_ctg_f32_down[qi]);
                                    enc.setRef(fl.layer_buf, 0);
                                    enc.setBuffer(fl.down_descs, 0, 1);
                                    enc.setBuffer(self.fitq_y_f32_buf, 0, 2);
                                    enc.setBuffer(self.moe_act_buf, 0, 3);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 5);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 6);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 7);
                                    enc.setValue(dn_p, 8);
                                    if (fitq_use_indirect) {
                                        enc.dispatchGroupsIndirect(self.ergo_bkt_cnt_buf, 64 + (4 + qi) * 16, .{ .width = 128, .height = 1, .depth = 1 });
                                    } else {
                                        enc.dispatchGroups(.{ .width = H / fitqCtgDivN(@intCast(qi + 2)), .height = max_t, .depth = sk_dn }, .{ .width = 128, .height = 1, .depth = 1 });
                                    }
                                } else {
                                    enc.setPipeline(ff.moe_bsk_down[qi]);
                                    enc.setRef(fl.layer_buf, 0);
                                    enc.setBuffer(fl.down_descs, 0, 1);
                                    enc.setBuffer(self.fitq_y_f32_buf, 0, 2);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                    enc.setValue(dn_p, 7);
                                    if (fitq_use_indirect) {
                                        enc.dispatchGroupsIndirect(self.ergo_bkt_cnt_buf, 64 + (4 + qi) * 16, .{ .width = 128, .height = 1, .depth = 1 });
                                    } else {
                                        enc.dispatchGroups(.{ .width = H / 128, .height = max_t, .depth = sk_dn }, .{ .width = 128, .height = 1, .depth = 1 });
                                    }
                                }
                            }
                        }
                        enc.barrier();

                        enc.setPipeline(ff.moe_down_reduce_rht_128_sq);
                        enc.setRef(fl.layer_buf, 0);
                        enc.setBuffer(fl.down_descs, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.ergo_moe_part_buf, 0, 3);
                        enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 4);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                        enc.setValue(dn_p, 6);
                        enc.setBuffer(self.fitq_sq_part_buf, 0, 7);
                        enc.dispatchGroups(.{ .width = H / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                    fuse_wsum_f32_into_res = true;
                    fitq_use_sq_part = true;
                } else {
                // Stage A (overlapped): Parallel 32-TG router logits + Shared Expert up_proj(+ReLU^2)!
                const ov_mode: u32 = if (std.c.getenv("ERGO_OVERLAP_SHARED")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0) else 0;
                const can_fuse_shared_base = (std.c.getenv("ERGO_NO_FUSED_DECODE") == null) and
                    (el.shared_up == .q8) and (el.shared_down == .q8) and (el.shared_up.q8.per_row == el.shared_down.q8.per_row) and
                    (el.tfq5_moe != null) and el.tfq5_moe.?.uniform_r6 and
                    (c.num_experts_per_tok == 8) and
                    (el.tfq5_moe.?.padded_inter == 4096) and (el.tfq5_moe.?.padded_hidden == 8192) and
                    (el.shared_up.q8.n == 8192) and (el.shared_down.q8.n == 8192);
                const can_fuse_shared_1 = (cur_rows == 1) and can_fuse_shared_base;
                const can_fuse_shared_bsk = (cur_rows >= 2 and cur_rows <= 16) and can_fuse_shared_base and
                    (std.c.getenv("ERGO_NO_FUSED_VERIFY") == null) and
                    (if (el.shared_up.q8.per_row) (ep.tfq5_bsk_shared_perrow_up != null and ep.tfq5_bsk_shared_perrow_down != null) else (ep.tfq5_bsk_shared_up != null and ep.tfq5_bsk_shared_down != null));
                const defer_shared = can_fuse_shared_1 or can_fuse_shared_bsk or ((ov_mode > 0) and (cur_rows <= 16) and (el.shared_up == .q8) and (el.tfq5_moe != null) and el.tfq5_moe.?.uniform_r6);

                if (cur_rows == 1 and (defer_shared or el.fitq_moe != null)) {
                    enc.setPipeline(ep.router_logits_1);
                    enc.setBuffer(self.normed_buf, 0, 0);
                    enc.setRef(el.gate_kernel_t, 1);
                    enc.setRef(el.router_bias, 2);
                    enc.setBuffer(self.ergo_router_probs_buf, 0, 3);
                    enc.setBuffer(self.ergo_router_scores_buf, 0, 4);
                    enc.setValue(rp, 5);
                    enc.dispatchGroups(.{ .width = c.n_routed_experts, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                } else if (cur_rows > 16 and ep.router_logits_nax != null) {
                    enc.setPipeline(ep.router_logits_nax.?);
                    enc.setBuffer(self.normed_buf, 0, 0);
                    enc.setRef(el.gate_kernel_t, 1);
                    enc.setRef(el.router_bias, 2);
                    enc.setBuffer(self.ergo_router_probs_buf, 0, 3);
                    enc.setBuffer(self.ergo_router_scores_buf, 0, 4);
                    enc.setValue(rp, 5);
                    enc.dispatchGroups(.{ .width = (c.n_routed_experts + 63) / 64, .height = (cur_rows + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                } else {
                    enc.setPipeline(ep.router_logits);
                    enc.setBuffer(self.normed_buf, 0, 0);
                    enc.setRef(el.gate_kernel_t, 1);
                    enc.setRef(el.router_bias, 2);
                    enc.setBuffer(self.ergo_router_probs_buf, 0, 3);
                    enc.setBuffer(self.ergo_router_scores_buf, 0, 4);
                    enc.setValue(rp, 5);
                    enc.dispatchGroups(.{ .width = (c.n_routed_experts + 7) / 8, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                }

                if (!defer_shared) {
                    if (el.shared_up == .q8) {
                        if (prequant_norm_i8) {
                            self.dispatchQ8PreQuant(&enc, el.shared_up.q8, self.proj_big_buf.view(0), cur_rows, false, true);
                            prequant_norm_i8 = false;
                        } else {
                            self.dispatchQ8(&enc, self.normed_buf.view(0), el.shared_up.q8, self.proj_big_buf.view(0), cur_rows, false, true);
                        }
                    } else if (el.shared_up == .fitq) {
                        self.dispatchFitqLinearEx(&enc, self.normed_buf.view(0), el.shared_up.fitq, self.proj_big_buf.view(0), cur_rows, false, true, fitq_pre_rotated);
                        fitq_pre_rotated = false;
                    } else {
                        self.dispatchQk(&enc, self.normed_buf.view(0), el.shared_up, self.sums_buf.view(0), self.proj_big_buf.view(0), cur_rows, 1);
                    }
                }
                fitq_pre_rotated = false;
                enc.barrier();

                // Stage B (overlapped): Router top-k select (+ Shared Expert down_proj when not deferred into MoE!)
                if (c.n_routed_experts == 256 and c.num_experts_per_tok <= 16) {
                    enc.setPipeline(ep.router_topk_256);
                    enc.setBuffer(self.ergo_router_probs_buf, 0, 0);
                    enc.setBuffer(self.ergo_router_scores_buf, 0, 1);
                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                    enc.setBuffer(self.moe_weights_buf, 0, 3);
                    enc.setValue(rp, 4);
                    enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                } else {
                    enc.setPipeline(ep.router_topk);
                    enc.setBuffer(self.ergo_router_probs_buf, 0, 0);
                    enc.setBuffer(self.ergo_router_scores_buf, 0, 1);
                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                    enc.setBuffer(self.moe_weights_buf, 0, 3);
                    enc.setValue(rp, 4);
                    enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                }

                const v14_reuse_shared_x_i8: bool = (!defer_shared) and (fitqEnvU32("ERGO_FITQ_V14_PP", 1) != 0) and
                    (std.c.getenv("ERGO_FITQ_NO_I8_PREFILL") == null) and (cur_rows >= 128) and (H == 8192) and
                    (el.shared_up == .fitq) and (el.fitq_moe != null) and
                    (el.fitq_moe.?.moe_inter <= 4096) and
                    (el.fitq_moe.?.up_rot_in == 1024) and (el.fitq_moe.?.up_rot_out == 128) and
                    (el.fitq_moe.?.down_rot_in == 1024) and (el.fitq_moe.?.down_rot_out == 128) and
                    (self.p.fitq != null and self.p.fitq.?.fast != null) and
                    (el.shared_up.fitq.rot_in == 1024) and (el.shared_up.fitq.rot_out == 128) and (el.shared_up.fitq.k == H) and
                    (el.shared_up.fitq.sign_in != null) and (el.fitq_moe.?.up_sign_in != null) and
                    (el.shared_up.fitq.sign_in.?.gpu_addr == el.fitq_moe.?.up_sign_in.?.gpu_addr);
                if (defer_shared or v14_reuse_shared_x_i8) {
                    enc.barrier();
                } else if (el.shared_up == .q8 or el.shared_up == .fitq) {
                    self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), cur_rows, 1);
                    enc.barrier();
                } else {
                    const sh_cnt: u32 = cur_rows * @as(u32, @intCast(c.moe_shared_intermediate_size));
                    enc.setPipeline(ep.relu2);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setValue(sh_cnt, 2);
                    enc.dispatchThreads(.{ .width = sh_cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                    self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), cur_rows, 1);
                    enc.barrier();
                }

                // Routed Experts (Split-K TFQ5 r2=6 + High-Occupancy Parallel Combine)
                if (el.tfq5_moe) |ml| {
                    const tp5 = self.p.tfq5.?;
                    const up_p = Tfq5MoeParams{
                        .rows = cur_rows,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .n = ml.padded_inter,
                        .k = ml.padded_hidden,
                        .orig_n = ml.moe_inter,
                        .orig_k = ml.hidden_size,
                        .add_res = 0,
                        .eps = c.rms_eps,
                    };
                    const dn_p = Tfq5MoeParams{
                        .rows = cur_rows,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .n = ml.padded_hidden,
                        .k = ml.padded_inter,
                        .orig_n = ml.hidden_size,
                        .orig_k = ml.moe_inter,
                        .add_res = 0,
                        .eps = c.rms_eps,
                    };
                    var used_fused_norm_bf16 = false;
                    if (ml.uniform_r6) {
                        const nax128_min: u32 = if (std.c.getenv("ERGO_NAX128_MIN")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch 1024) else 1024;
                        const nax_i8_min: u32 = if (std.c.getenv("ERGO_NAX_I8_MIN")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch 256) else 256;
                        const want_tfq5_nax = cur_rows >= 17 and c.n_routed_experts <= 256 and ep.tfq5_up_nax != null and ep.tfq5_down_nax != null and std.c.getenv("ERGO_NO_TFQ5_NAX") == null;
                        const want_tfq5_nax_i8 = want_tfq5_nax and cur_rows >= nax_i8_min and ml.padded_hidden == ml.hidden_size and ml.padded_inter == ml.moe_inter and (ml.hidden_size & 127) == 0 and (ml.moe_inter & 127) == 0 and ml.hidden_size <= 8192 and ep.tfq5_pre_fwht_x_packed_i8 != null and ep.tfq5_up_nax256_i8 != null and ep.tfq5_up_post_fwht_i8 != null and ep.tfq5_down_nax256_i8 != null and ep.tfq5_down_post_fwht_norm_bf16_bucketed != null and ep.tfq5_down_post_fwht_norm_bf16 != null and std.c.getenv("ERGO_NO_PREFILL_INT8") == null and std.c.getenv("ERGO_NO_TFQ5_NAX128") == null;
                        const want_tfq5_nax128 = !want_tfq5_nax_i8 and want_tfq5_nax and cur_rows >= nax128_min and ml.padded_hidden == ml.hidden_size and (ml.hidden_size & 127) == 0 and ml.hidden_size <= 8192 and ep.tfq5_up_nax128 != null and ep.tfq5_down_nax128 != null and ep.tfq5_up_post_fwht != null and ep.tfq5_down_post_fwht_norm_bf16 != null and std.c.getenv("ERGO_NO_TFQ5_NAX128") == null;
                        if (!want_tfq5_nax128 and !want_tfq5_nax_i8) {
                            // 1. Pre-rotate X with su_up + FWHT-128 once per (row, slot)
                            enc.setPipeline(tp5.moe_pre_fwht_x_bf16);
                            enc.setBuffer(ml.su_sv_buf, 0, 0);
                            enc.setBuffer(ml.up_descs_buf, 0, 1);
                            enc.setBuffer(self.normed_buf, 0, 2);
                            enc.setBuffer(self.moe_inds_buf, 0, 3);
                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                            enc.setValue(up_p, 5);
                            enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = cur_rows }, .{ .width = 32, .height = 1, .depth = 1 });
                            if ((can_fuse_shared_1 or can_fuse_shared_bsk) and el.shared_up.q8.rht512) {
                                enc.setPipeline(ep.rht512_bf16);
                                enc.setBuffer(self.normed_buf, 0, 0);
                                enc.setBuffer(self.ergo_rht_x_buf, 0, 1);
                                enc.setValue(ErgoQ8Params{ .rows = cur_rows, .n = el.shared_up.q8.n, .k = el.shared_up.q8.k, .add_res = 0 }, 2);
                                enc.dispatchGroups(.{ .width = el.shared_up.q8.k / 512, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            }
                            if (cur_rows >= 2 and cur_rows <= 16 and !want_tfq5_nax and c.n_routed_experts <= 256 and std.c.getenv("ERGO_NO_BUCKET_OVERLAP") == null) {
                                enc.setPipeline(tp5.moe_bucket);
                                enc.setBuffer(self.moe_inds_buf, 0, 0);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 1);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 2);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 3);
                                enc.setValue(Tfq5BucketParams{
                                    .total_slots = cur_rows * @as(u32, @intCast(c.num_experts_per_tok)),
                                    .n_experts = @intCast(c.n_routed_experts),
                                    .chunk_m = 8,
                                }, 4);
                                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            }
                            enc.barrier();
                        }

                        if (cur_rows == 1 and ((ml.padded_hidden / 128) % 16 == 0) and ((ml.padded_inter / 128) % 8 == 0)) {
                            const sk_up: u32 = 16;
                            const sk_dn: u32 = 8;
                            const up_skp = Tfq5SplitKParams{ .top_k = @intCast(c.num_experts_per_tok), .n = ml.padded_inter, .k = ml.padded_hidden, .orig_n = ml.moe_inter, .split_k = sk_up };
                            if (can_fuse_shared_1) {
                                const qm = el.shared_up.q8;
                                const n_rb_up: u32 = ml.padded_inter / 128;
                                const qpr_up: u32 = n_rb_up / 8;
                                const sp_sh = Tfq5SplitKSharedParams{
                                    .top_k = @intCast(c.num_experts_per_tok),
                                    .n = ml.padded_inter,
                                    .k = ml.padded_hidden,
                                    .orig_n = ml.moe_inter,
                                    .split_k = sk_up,
                                    .q8_n = qm.n,
                                    .q8_k = qm.k,
                                    .q_per_row = qpr_up,
                                };
                                enc.setPipeline(if (qm.per_row) tp5.moe_r6_splitk_dot_shared_perrow_up else tp5.moe_r6_splitk_dot_shared_up);
                                enc.setBuffer(ml.weights_buf, 0, 0);
                                enc.setBuffer(ml.scales_buf, 0, 1);
                                enc.setRef(ml.lut_fp16, 2);
                                enc.setBuffer(ml.up_descs_buf, 0, 3);
                                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                enc.setBuffer(self.moe_inds_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                enc.setBuffer(if (qm.rht512) self.ergo_rht_x_buf else self.normed_buf, 0, 7);
                                enc.setRef(qm.codes, 8);
                                enc.setRef(qm.scales, 9);
                                enc.setBuffer(self.proj_big_buf, 0, 10);
                                enc.setValue(sp_sh, 11);
                                enc.dispatchGroups(.{ .width = n_rb_up + qpr_up, .height = sk_up, .depth = c.num_experts_per_tok }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            } else {
                                if (defer_shared and ov_mode == 1) {
                                    self.dispatchQ8(&enc, self.normed_buf.view(0), el.shared_up.q8, self.proj_big_buf.view(0), cur_rows, false, true);
                                }
                                enc.setPipeline(tp5.moe_r6_splitk_dot);
                                enc.setBuffer(ml.weights_buf, 0, 0);
                                enc.setBuffer(ml.scales_buf, 0, 1);
                                enc.setRef(ml.lut_fp16, 2);
                                enc.setBuffer(ml.up_descs_buf, 0, 3);
                                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                enc.setBuffer(self.moe_inds_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                enc.setValue(up_skp, 7);
                                enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = sk_up, .depth = c.num_experts_per_tok }, .{ .width = 256, .height = 1, .depth = 1 });
                                if (defer_shared and ov_mode >= 2) {
                                    self.dispatchQ8(&enc, self.normed_buf.view(0), el.shared_up.q8, self.proj_big_buf.view(0), cur_rows, false, true);
                                }
                                enc.barrier();
                            }

                            const use_sparse_sh_dn = can_fuse_shared_1 and (el.shared_down.q8.tiled_codes != null) and (el.shared_down.q8.tiled_scales != null);
                            const sp_sk_sh: u32 = if (std.c.getenv("ERGO_SPARSE_SK")) |v| @min(@as(u32, 32), @max(@as(u32, 1), std.fmt.parseInt(u32, std.mem.span(v), 10) catch 16)) else 16;
                            enc.setPipeline(tp5.moe_up_r6_reduce_rot);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                            enc.setBuffer(ml.su_sv_buf, 0, 1);
                            enc.setBuffer(ml.up_descs_buf, 0, 2);
                            enc.setBuffer(ml.down_descs_buf, 0, 3);
                            enc.setBuffer(self.moe_inds_buf, 0, 4);
                            enc.setBuffer(self.moe_act_buf, 0, 5);
                            enc.setValue(up_skp, 6);
                            enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            if (use_sparse_sh_dn) {
                                const qm = el.shared_down.q8;
                                const spp = ErgoSparseQ8Params{ .n = qm.n, .k = qm.k, .split_k = sp_sk_sh, .add_res = 0 };
                                enc.setPipeline(ep.compact_x_g32_r1);
                                enc.setBuffer(self.proj_big_buf, 0, 0);
                                enc.setBuffer(self.ergo_sparse_meta_buf, 0, 1);
                                enc.setBuffer(self.ergo_sparse_meta_buf, 4096, 2);
                                enc.setBuffer(self.ergo_sparse_meta_buf, 36864, 3);
                                enc.setValue(spp, 4);
                                enc.dispatchGroups(.{ .width = qm.k / 32, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            } else if (can_fuse_shared_1 and el.shared_down.q8.rht512) {
                                enc.setPipeline(ep.rht512_bf16);
                                enc.setBuffer(self.proj_big_buf, 0, 0);
                                enc.setBuffer(self.ergo_rht_x_buf, 0, 1);
                                enc.setValue(ErgoQ8Params{ .rows = 1, .n = el.shared_down.q8.n, .k = el.shared_down.q8.k, .add_res = 0 }, 2);
                                enc.dispatchGroups(.{ .width = el.shared_down.q8.k / 512, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            const dn_skp = Tfq5SplitKParams{ .top_k = @intCast(c.num_experts_per_tok), .n = ml.padded_hidden, .k = ml.padded_inter, .orig_n = ml.hidden_size, .split_k = sk_dn };
                            if (use_sparse_sh_dn) {
                                const qm = el.shared_down.q8;
                                const spp = ErgoSparseQ8Params{ .n = qm.n, .k = qm.k, .split_k = sp_sk_sh, .add_res = 0 };
                                enc.setPipeline(ep.q8_sparse_tiled_u4_r1);
                                enc.setRef(qm.tiled_codes.?, 0);
                                enc.setRef(qm.tiled_scales.?, 1);
                                enc.setBuffer(self.ergo_sparse_meta_buf, 0, 2);
                                enc.setBuffer(self.ergo_sparse_meta_buf, 4096, 3);
                                enc.setBuffer(self.ergo_sparse_meta_buf, 36864, 4);
                                enc.setBuffer(self.ergo_sparse_part_buf, 0, 5);
                                enc.setValue(spp, 6);
                                enc.dispatchGroups(.{ .width = qm.n / 512, .height = sp_sk_sh, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                                enc.setPipeline(tp5.moe_r6_splitk_dot);
                                enc.setBuffer(ml.weights_buf, 0, 0);
                                enc.setBuffer(ml.scales_buf, 0, 1);
                                enc.setRef(ml.lut_fp16, 2);
                                enc.setBuffer(ml.down_descs_buf, 0, 3);
                                enc.setBuffer(self.moe_act_buf, 0, 4);
                                enc.setBuffer(self.moe_inds_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                enc.setValue(dn_skp, 7);
                                enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = sk_dn, .depth = c.num_experts_per_tok }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            } else if (can_fuse_shared_1) {
                                const qm = el.shared_down.q8;
                                const n_rb_dn: u32 = ml.padded_hidden / 128;
                                const qpr_dn: u32 = n_rb_dn / 8;
                                const sp_sh = Tfq5SplitKSharedParams{
                                    .top_k = @intCast(c.num_experts_per_tok),
                                    .n = ml.padded_hidden,
                                    .k = ml.padded_inter,
                                    .orig_n = ml.hidden_size,
                                    .split_k = sk_dn,
                                    .q8_n = qm.n,
                                    .q8_k = qm.k,
                                    .q_per_row = qpr_dn,
                                };
                                enc.setPipeline(if (qm.per_row) tp5.moe_r6_splitk_dot_shared_perrow_down else tp5.moe_r6_splitk_dot_shared_down);
                                enc.setBuffer(ml.weights_buf, 0, 0);
                                enc.setBuffer(ml.scales_buf, 0, 1);
                                enc.setRef(ml.lut_fp16, 2);
                                enc.setBuffer(ml.down_descs_buf, 0, 3);
                                enc.setBuffer(self.moe_act_buf, 0, 4);
                                enc.setBuffer(self.moe_inds_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                enc.setBuffer(if (qm.rht512) self.ergo_rht_x_buf else self.proj_big_buf, 0, 7);
                                enc.setRef(qm.codes, 8);
                                enc.setRef(qm.scales, 9);
                                enc.setBuffer(self.moe_shared_out_buf, 0, 10);
                                enc.setValue(sp_sh, 11);
                                enc.dispatchGroups(.{ .width = n_rb_dn + qpr_dn, .height = sk_dn, .depth = c.num_experts_per_tok }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            } else {
                                if (defer_shared and ov_mode == 1) {
                                    self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), cur_rows, 1);
                                }
                                enc.setPipeline(tp5.moe_r6_splitk_dot);
                                enc.setBuffer(ml.weights_buf, 0, 0);
                                enc.setBuffer(ml.scales_buf, 0, 1);
                                enc.setRef(ml.lut_fp16, 2);
                                enc.setBuffer(ml.down_descs_buf, 0, 3);
                                enc.setBuffer(self.moe_act_buf, 0, 4);
                                enc.setBuffer(self.moe_inds_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                enc.setValue(dn_skp, 7);
                                enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = sk_dn, .depth = c.num_experts_per_tok }, .{ .width = 256, .height = 1, .depth = 1 });
                                if (defer_shared and ov_mode >= 2) {
                                    self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), cur_rows, 1);
                                }
                                enc.barrier();
                            }

                            if (std.c.getenv("ERGO_FUSED_DOWN_REDUCE") != null and ml.padded_hidden == ml.hidden_size and ml.hidden_size <= 8192) {
                                enc.setPipeline(tp5.moe_down_r6_reduce_norm_bf16);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                enc.setBuffer(ml.su_sv_buf, 0, 1);
                                enc.setBuffer(ml.down_descs_buf, 0, 2);
                                enc.setBuffer(self.moe_inds_buf, 0, 3);
                                enc.setRef(el.expert_output_norm, 4);
                                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 5);
                                enc.setValue(Tfq5DownReduceNormParams{
                                    .top_k = @intCast(c.num_experts_per_tok),
                                    .n = ml.padded_hidden,
                                    .k = ml.padded_inter,
                                    .orig_n = ml.hidden_size,
                                    .split_k = sk_dn,
                                    .eps = c.rms_eps,
                                }, 6);
                                enc.dispatchGroups(.{ .width = c.num_experts_per_tok, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                if (use_sparse_sh_dn) {
                                    const qm = el.shared_down.q8;
                                    const spp = ErgoSparseQ8Params{ .n = qm.n, .k = qm.k, .split_k = sp_sk_sh, .add_res = 0 };
                                    enc.setPipeline(ep.q8_sparse_reduce_bf16);
                                    enc.setBuffer(self.ergo_sparse_part_buf, 0, 0);
                                    enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                                    enc.setValue(spp, 2);
                                    enc.dispatchGroups(.{ .width = qm.n / 1024, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                }
                                enc.barrier();
                                used_fused_norm_bf16 = true;
                            } else {
                                enc.setPipeline(tp5.moe_down_r6_reduce_f32);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                enc.setBuffer(ml.su_sv_buf, 0, 1);
                                enc.setBuffer(ml.down_descs_buf, 0, 2);
                                enc.setBuffer(self.moe_inds_buf, 0, 3);
                                enc.setBuffer(self.ergo_expert_f32_buf, 0, 4);
                                enc.setValue(dn_skp, 5);
                                enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                                if (use_sparse_sh_dn) {
                                    const qm = el.shared_down.q8;
                                    const spp = ErgoSparseQ8Params{ .n = qm.n, .k = qm.k, .split_k = sp_sk_sh, .add_res = 0 };
                                    enc.setPipeline(ep.q8_sparse_reduce_bf16);
                                    enc.setBuffer(self.ergo_sparse_part_buf, 0, 0);
                                    enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                                    enc.setValue(spp, 2);
                                    enc.dispatchGroups(.{ .width = qm.n / 1024, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                }
                                enc.barrier();
                            }
                        } else if (cur_rows >= 2 and c.n_routed_experts <= 256) {
                            const total_slots_u: u32 = cur_rows * @as(u32, @intCast(c.num_experts_per_tok));
                            const use_tfq5_nax = want_tfq5_nax;
                            const use_tfq5_nax_i8 = want_tfq5_nax_i8;
                            const use_tfq5_nax128 = want_tfq5_nax128;
                            const i8_cm_env = std.c.getenv("ERGO_I8_CM");
                            const i8_cm_cfg: u32 = if (i8_cm_env) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0) else 0;
                            const heavy_min_cfg: u32 = if (std.c.getenv("ERGO_HEAVY_MIN")) |v| @min(@as(u32, 256), @max(@as(u32, 129), std.fmt.parseInt(u32, std.mem.span(v), 10) catch 256)) else 256;
                            const use_i8_hybrid = use_tfq5_nax_i8 and (i8_cm_cfg == 0) and ep.tfq5_up_nax128_i8 != null and ep.tfq5_down_nax128_i8 != null and ep.tfq5_up_nax256_i8 != null and ep.tfq5_down_nax256_i8 != null;
                            const use_i8_4tier = use_i8_hybrid and (std.c.getenv("ERGO_NO_4TIER") == null) and ep.tfq5_up_nax32_i8 != null and ep.tfq5_down_nax32_i8 != null and ep.tfq5_up_nax16_i8 != null and ep.tfq5_down_nax16_i8 != null;
                            const use_i8_128 = use_tfq5_nax_i8 and !use_i8_hybrid and (i8_cm_cfg <= 128) and ep.tfq5_up_nax128_i8 != null and ep.tfq5_down_nax128_i8 != null;
                            const max_heavy_tasks: u32 = if (use_i8_hybrid) (total_slots_u / heavy_min_cfg) else 0;
                            const max_light_tasks: u32 = if (use_i8_hybrid) @min(total_slots_u, @as(u32, @intCast(c.n_routed_experts)) * 2) else 0;
                            const max_tail_tasks: u32 = if (use_i8_4tier) @min(total_slots_u, @as(u32, @intCast(c.n_routed_experts))) else 0;
                            const light_packed_off: usize = ((@as(usize, @max(max_heavy_tasks, 1)) * 12) + 255) & ~@as(usize, 255);
                            const t32_packed_off: usize = light_packed_off + (((@as(usize, @max(max_light_tasks, 1)) * 12) + 255) & ~@as(usize, 255));
                            const t16_packed_off: usize = t32_packed_off + (((@as(usize, @max(max_tail_tasks, 1)) * 12) + 255) & ~@as(usize, 255));
                            const bkt_cm: u32 = if (use_i8_128) 128 else if (use_tfq5_nax_i8) 256 else if (use_tfq5_nax128) 128 else if (use_tfq5_nax) 64 else 8;
                            if (use_i8_4tier) {
                                enc.setPipeline(tp5.moe_bucket_4tier);
                                enc.setBuffer(self.moe_inds_buf, 0, 0);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 1);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 2);
                                enc.setBuffer(self.ergo_bkt_off_buf, light_packed_off, 3);
                                enc.setBuffer(self.ergo_bkt_off_buf, t32_packed_off, 4);
                                enc.setBuffer(self.ergo_bkt_off_buf, t16_packed_off, 5);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 6);
                                enc.setValue(Tfq5BucketParams{
                                    .total_slots = total_slots_u,
                                    .n_experts = @intCast(c.n_routed_experts),
                                    .chunk_m = heavy_min_cfg,
                                }, 7);
                                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            } else if (use_i8_hybrid) {
                                enc.setPipeline(tp5.moe_bucket_hybrid);
                                enc.setBuffer(self.moe_inds_buf, 0, 0);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 1);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 2);
                                enc.setBuffer(self.ergo_bkt_off_buf, light_packed_off, 3);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 4);
                                enc.setValue(Tfq5BucketParams{
                                    .total_slots = total_slots_u,
                                    .n_experts = @intCast(c.n_routed_experts),
                                    .chunk_m = heavy_min_cfg,
                                }, 5);
                                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            } else if (!(cur_rows >= 2 and cur_rows <= 16 and !want_tfq5_nax and bkt_cm == 8 and std.c.getenv("ERGO_NO_BUCKET_OVERLAP") == null)) {
                                enc.setPipeline(tp5.moe_bucket);
                                enc.setBuffer(self.moe_inds_buf, 0, 0);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 1);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 2);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 3);
                                enc.setValue(Tfq5BucketParams{
                                    .total_slots = total_slots_u,
                                    .n_experts = @intCast(c.n_routed_experts),
                                    .chunk_m = bkt_cm,
                                }, 4);
                                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            }

                            const max_tasks: u32 = @min(total_slots_u, @as(u32, @intCast(c.n_routed_experts)) + (total_slots_u + bkt_cm - 1) / bkt_cm);
                            const def_up: u32 = if (cur_rows <= 4) 16 else 8;
                            const def_dn: u32 = if (cur_rows <= 4) 8 else 4;
                            const bsk_up: u32 = if (std.c.getenv("ERGO_BSK_UP")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch def_up) else def_up;
                            const bsk_dn: u32 = if (std.c.getenv("ERGO_BSK_DN")) |v| (std.fmt.parseInt(u32, std.mem.span(v), 10) catch def_dn) else def_dn;
                            const use_bsk = cur_rows <= 16 and bsk_up >= 2 and bsk_dn >= 2 and bsk_up <= 16 and bsk_dn <= 8 and ((ml.padded_hidden / 128) % bsk_up == 0) and ((ml.padded_inter / 128) % bsk_dn == 0);
                            if (use_bsk) {
                                const up_skp = Tfq5SplitKParams{ .top_k = total_slots_u, .n = ml.padded_inter, .k = ml.padded_hidden, .orig_n = ml.moe_inter, .split_k = bsk_up };
                                if (can_fuse_shared_bsk) {
                                    const qm = el.shared_up.q8;
                                    const n_rb_up: u32 = ml.padded_inter / 128;
                                    const qpr_up: u32 = n_rb_up / 8;
                                    const q_tot: u32 = (qm.n + 63) / 64;
                                    const n_qy: u32 = (q_tot + qpr_up * bsk_up - 1) / (qpr_up * bsk_up);
                                    const q_ystep: u32 = @max(@as(u32, 1), @min(max_tasks, cur_rows * 5) / n_qy);
                                    enc.setPipeline(if (qm.per_row) ep.tfq5_bsk_shared_perrow_up.? else ep.tfq5_bsk_shared_up.?);
                                    enc.setBuffer(ml.weights_buf, 0, 0);
                                    enc.setBuffer(ml.scales_buf, 0, 1);
                                    enc.setRef(ml.lut_fp16, 2);
                                    enc.setBuffer(ml.up_descs_buf, 0, 3);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 5);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 6);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 7);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 8);
                                    enc.setBuffer(if (qm.rht512) self.ergo_rht_x_buf else self.normed_buf, 0, 9);
                                    enc.setRef(qm.codes, 10);
                                    enc.setRef(qm.scales, 11);
                                    enc.setBuffer(self.proj_big_buf, 0, 12);
                                    enc.setValue(Tfq5BatchedSplitKSharedParams{
                                        .top_k = total_slots_u,
                                        .n = ml.padded_inter,
                                        .k = ml.padded_hidden,
                                        .orig_n = ml.moe_inter,
                                        .split_k = bsk_up,
                                        .rows = cur_rows,
                                        .q8_n = qm.n,
                                        .q8_k = qm.k,
                                        .q_per_row = qpr_up,
                                        .q_ystep = q_ystep,
                                        .q_total_tgs = q_tot,
                                    }, 13);
                                    enc.dispatchGroups(.{ .width = n_rb_up + qpr_up, .height = max_tasks, .depth = bsk_up }, .{ .width = 256, .height = 1, .depth = 1 });
                                    enc.barrier();
                                } else {
                                    if (defer_shared and ov_mode == 1) {
                                        self.dispatchQ8(&enc, self.normed_buf.view(0), el.shared_up.q8, self.proj_big_buf.view(0), cur_rows, false, true);
                                    }
                                    enc.setPipeline(tp5.moe_r6_batched_splitk_dot);
                                    enc.setBuffer(ml.weights_buf, 0, 0);
                                    enc.setBuffer(ml.scales_buf, 0, 1);
                                    enc.setRef(ml.lut_fp16, 2);
                                    enc.setBuffer(ml.up_descs_buf, 0, 3);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 5);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 6);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 7);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 8);
                                    enc.setValue(up_skp, 9);
                                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = max_tasks, .depth = bsk_up }, .{ .width = 256, .height = 1, .depth = 1 });
                                    if (defer_shared and ov_mode >= 2) {
                                        self.dispatchQ8(&enc, self.normed_buf.view(0), el.shared_up.q8, self.proj_big_buf.view(0), cur_rows, false, true);
                                    }
                                    enc.barrier();
                                }

                                enc.setPipeline(tp5.moe_up_r6_reduce_rot);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                enc.setBuffer(ml.su_sv_buf, 0, 1);
                                enc.setBuffer(ml.up_descs_buf, 0, 2);
                                enc.setBuffer(ml.down_descs_buf, 0, 3);
                                enc.setBuffer(self.moe_inds_buf, 0, 4);
                                enc.setBuffer(self.moe_act_buf, 0, 5);
                                enc.setValue(up_skp, 6);
                                enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = total_slots_u, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                                if (can_fuse_shared_bsk and el.shared_down.q8.rht512) {
                                    enc.setPipeline(ep.rht512_bf16);
                                    enc.setBuffer(self.proj_big_buf, 0, 0);
                                    enc.setBuffer(self.ergo_rht_x_buf, 0, 1);
                                    enc.setValue(ErgoQ8Params{ .rows = cur_rows, .n = el.shared_down.q8.n, .k = el.shared_down.q8.k, .add_res = 0 }, 2);
                                    enc.dispatchGroups(.{ .width = el.shared_down.q8.k / 512, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                                }
                                enc.barrier();

                                const dn_skp = Tfq5SplitKParams{ .top_k = total_slots_u, .n = ml.padded_hidden, .k = ml.padded_inter, .orig_n = ml.hidden_size, .split_k = bsk_dn };
                                if (can_fuse_shared_bsk) {
                                    const qm = el.shared_down.q8;
                                    const n_rb_dn: u32 = ml.padded_hidden / 128;
                                    const qpr_dn: u32 = n_rb_dn / 8;
                                    const q_tot: u32 = (qm.n + 63) / 64;
                                    const n_qy: u32 = (q_tot + qpr_dn * bsk_dn - 1) / (qpr_dn * bsk_dn);
                                    const q_ystep: u32 = @max(@as(u32, 1), @min(max_tasks, cur_rows * 5) / n_qy);
                                    enc.setPipeline(if (qm.per_row) ep.tfq5_bsk_shared_perrow_down.? else ep.tfq5_bsk_shared_down.?);
                                    enc.setBuffer(ml.weights_buf, 0, 0);
                                    enc.setBuffer(ml.scales_buf, 0, 1);
                                    enc.setRef(ml.lut_fp16, 2);
                                    enc.setBuffer(ml.down_descs_buf, 0, 3);
                                    enc.setBuffer(self.moe_act_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 5);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 6);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 7);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 8);
                                    enc.setBuffer(if (qm.rht512) self.ergo_rht_x_buf else self.proj_big_buf, 0, 9);
                                    enc.setRef(qm.codes, 10);
                                    enc.setRef(qm.scales, 11);
                                    enc.setBuffer(self.moe_shared_out_buf, 0, 12);
                                    enc.setValue(Tfq5BatchedSplitKSharedParams{
                                        .top_k = total_slots_u,
                                        .n = ml.padded_hidden,
                                        .k = ml.padded_inter,
                                        .orig_n = ml.hidden_size,
                                        .split_k = bsk_dn,
                                        .rows = cur_rows,
                                        .q8_n = qm.n,
                                        .q8_k = qm.k,
                                        .q_per_row = qpr_dn,
                                        .q_ystep = q_ystep,
                                        .q_total_tgs = q_tot,
                                    }, 13);
                                    enc.dispatchGroups(.{ .width = n_rb_dn + qpr_dn, .height = max_tasks, .depth = bsk_dn }, .{ .width = 256, .height = 1, .depth = 1 });
                                    enc.barrier();
                                } else {
                                    if (defer_shared and ov_mode == 1) {
                                        self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), cur_rows, 1);
                                    }
                                    enc.setPipeline(tp5.moe_r6_batched_splitk_dot);
                                    enc.setBuffer(ml.weights_buf, 0, 0);
                                    enc.setBuffer(ml.scales_buf, 0, 1);
                                    enc.setRef(ml.lut_fp16, 2);
                                    enc.setBuffer(ml.down_descs_buf, 0, 3);
                                    enc.setBuffer(self.moe_act_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 5);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 6);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 7);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 8);
                                    enc.setValue(dn_skp, 9);
                                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = max_tasks, .depth = bsk_dn }, .{ .width = 256, .height = 1, .depth = 1 });
                                    if (defer_shared and ov_mode >= 2) {
                                        self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), cur_rows, 1);
                                    }
                                    enc.barrier();
                                }

                                if (std.c.getenv("ERGO_FUSED_DOWN_REDUCE") != null and ml.padded_hidden == ml.hidden_size and ml.hidden_size <= 8192) {
                                    enc.setPipeline(tp5.moe_down_r6_reduce_norm_bf16);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                    enc.setBuffer(ml.su_sv_buf, 0, 1);
                                    enc.setBuffer(ml.down_descs_buf, 0, 2);
                                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                                    enc.setRef(el.expert_output_norm, 4);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 5);
                                    enc.setValue(Tfq5DownReduceNormParams{
                                        .top_k = total_slots_u,
                                        .n = ml.padded_hidden,
                                        .k = ml.padded_inter,
                                        .orig_n = ml.hidden_size,
                                        .split_k = bsk_dn,
                                        .eps = c.rms_eps,
                                    }, 6);
                                    enc.dispatchGroups(.{ .width = total_slots_u, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                    enc.barrier();
                                    used_fused_norm_bf16 = true;
                                } else {
                                    enc.setPipeline(tp5.moe_down_r6_reduce_f32);
                                    enc.setBuffer(self.ergo_moe_part_buf, 0, 0);
                                    enc.setBuffer(ml.su_sv_buf, 0, 1);
                                    enc.setBuffer(ml.down_descs_buf, 0, 2);
                                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 4);
                                    enc.setValue(dn_skp, 5);
                                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = total_slots_u, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                                    enc.barrier();
                                }
                            } else if (use_tfq5_nax) {
                                if (use_tfq5_nax_i8) {
                                    const x_sc_off: usize = (@as(usize, total_slots_u) * ml.padded_hidden + 255) & ~@as(usize, 255);
                                    const act_sc_off: usize = (@as(usize, total_slots_u) * ml.padded_inter + 255) & ~@as(usize, 255);

                                    enc.setPipeline(ep.tfq5_pre_fwht_x_packed_i8.?);
                                    enc.setBuffer(ml.su_sv_buf, 0, 0);
                                    enc.setBuffer(ml.up_descs_buf, 0, 1);
                                    enc.setBuffer(self.normed_buf, 0, 2);
                                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 4);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 5);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 6);
                                    enc.setValue(up_p, 7);
                                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = (total_slots_u + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                    enc.barrier();

                                    if (use_i8_hybrid) {
                                        if (max_heavy_tasks > 0) {
                                            enc.setPipeline(ep.tfq5_up_nax256_i8.?);
                                            enc.setBuffer(ml.weights_buf, 0, 0);
                                            enc.setBuffer(ml.scales_buf, 0, 1);
                                            enc.setRef(ml.lut_i8, 2);
                                            enc.setBuffer(ml.up_descs_buf, 0, 3);
                                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                            enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 5);
                                            enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 6);
                                            enc.setBuffer(self.ergo_bkt_off_buf, 0, 7);
                                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                            enc.setValue(up_p, 10);
                                            enc.setValue(ml.lut_i8_scale, 11);
                                            enc.dispatchGroups(.{ .width = ml.padded_inter / 64, .height = max_heavy_tasks, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                        }
                                        // Disjoint output rows: overlap light_128 directly with heavy_256 (NO barrier!)
                                        enc.setPipeline(ep.tfq5_up_nax128_i8.?);
                                        enc.setBuffer(ml.weights_buf, 0, 0);
                                        enc.setBuffer(ml.scales_buf, 0, 1);
                                        enc.setRef(ml.lut_i8, 2);
                                        enc.setBuffer(ml.up_descs_buf, 0, 3);
                                        enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                        enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 5);
                                        enc.setBuffer(self.ergo_bkt_cnt_buf, 256, 6);
                                        enc.setBuffer(self.ergo_bkt_off_buf, light_packed_off, 7);
                                        enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                        enc.setValue(up_p, 10);
                                        enc.setValue(ml.lut_i8_scale, 11);
                                        enc.dispatchGroups(.{ .width = ml.padded_inter / 64, .height = max_light_tasks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                        if (use_i8_4tier and max_tail_tasks > 0) {
                                            enc.setPipeline(ep.tfq5_up_nax32_i8.?);
                                            enc.setBuffer(ml.weights_buf, 0, 0);
                                            enc.setBuffer(ml.scales_buf, 0, 1);
                                            enc.setRef(ml.lut_i8, 2);
                                            enc.setBuffer(ml.up_descs_buf, 0, 3);
                                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                            enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 5);
                                            enc.setBuffer(self.ergo_bkt_cnt_buf, 512, 6);
                                            enc.setBuffer(self.ergo_bkt_off_buf, t32_packed_off, 7);
                                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                            enc.setValue(up_p, 10);
                                            enc.setValue(ml.lut_i8_scale, 11);
                                            enc.dispatchGroups(.{ .width = ml.padded_inter / 64, .height = max_tail_tasks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

                                            enc.setPipeline(ep.tfq5_up_nax16_i8.?);
                                            enc.setBuffer(ml.weights_buf, 0, 0);
                                            enc.setBuffer(ml.scales_buf, 0, 1);
                                            enc.setRef(ml.lut_i8, 2);
                                            enc.setBuffer(ml.up_descs_buf, 0, 3);
                                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                            enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 5);
                                            enc.setBuffer(self.ergo_bkt_cnt_buf, 768, 6);
                                            enc.setBuffer(self.ergo_bkt_off_buf, t16_packed_off, 7);
                                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                            enc.setValue(up_p, 10);
                                            enc.setValue(ml.lut_i8_scale, 11);
                                            enc.dispatchGroups(.{ .width = ml.padded_inter / 64, .height = max_tail_tasks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                        }
                                    } else {
                                        enc.setPipeline(if (use_i8_128) ep.tfq5_up_nax128_i8.? else ep.tfq5_up_nax256_i8.?);
                                        enc.setBuffer(ml.weights_buf, 0, 0);
                                        enc.setBuffer(ml.scales_buf, 0, 1);
                                        enc.setRef(ml.lut_i8, 2);
                                        enc.setBuffer(ml.up_descs_buf, 0, 3);
                                        enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                        enc.setBuffer(self.ergo_moe_xrot_buf, x_sc_off, 5);
                                        enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 6);
                                        enc.setBuffer(self.ergo_bkt_off_buf, 0, 7);
                                        enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                        enc.setValue(up_p, 10);
                                        enc.setValue(ml.lut_i8_scale, 11);
                                        enc.dispatchGroups(.{ .width = ml.padded_inter / 64, .height = max_tasks, .depth = 1 }, .{ .width = if (use_i8_128) 128 else 256, .height = 1, .depth = 1 });
                                    }
                                    enc.barrier();

                                    enc.setPipeline(ep.tfq5_up_post_fwht_i8.?);
                                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                                    enc.setBuffer(ml.su_sv_buf, 0, 1);
                                    enc.setBuffer(ml.up_descs_buf, 0, 2);
                                    enc.setBuffer(ml.down_descs_buf, 0, 3);
                                    enc.setBuffer(self.moe_inds_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                                    enc.setBuffer(self.moe_act_buf, 0, 6);
                                    enc.setBuffer(self.moe_act_buf, act_sc_off, 7);
                                    enc.setValue(up_p, 8);
                                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = (total_slots_u + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                    enc.barrier();

                                    if (use_i8_hybrid) {
                                        if (max_heavy_tasks > 0) {
                                            enc.setPipeline(ep.tfq5_down_nax256_i8.?);
                                            enc.setBuffer(ml.weights_buf, 0, 0);
                                            enc.setBuffer(ml.scales_buf, 0, 1);
                                            enc.setRef(ml.lut_i8, 2);
                                            enc.setBuffer(ml.down_descs_buf, 0, 3);
                                            enc.setBuffer(self.moe_act_buf, 0, 4);
                                            enc.setBuffer(self.moe_act_buf, act_sc_off, 5);
                                            enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 6);
                                            enc.setBuffer(self.ergo_bkt_off_buf, 0, 7);
                                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                            enc.setValue(dn_p, 10);
                                            enc.setValue(ml.lut_i8_scale, 11);
                                            enc.dispatchGroups(.{ .width = ml.padded_hidden / 64, .height = max_heavy_tasks, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                        }
                                        enc.setPipeline(ep.tfq5_down_nax128_i8.?);
                                        enc.setBuffer(ml.weights_buf, 0, 0);
                                        enc.setBuffer(ml.scales_buf, 0, 1);
                                        enc.setRef(ml.lut_i8, 2);
                                        enc.setBuffer(ml.down_descs_buf, 0, 3);
                                        enc.setBuffer(self.moe_act_buf, 0, 4);
                                        enc.setBuffer(self.moe_act_buf, act_sc_off, 5);
                                        enc.setBuffer(self.ergo_bkt_cnt_buf, 256, 6);
                                        enc.setBuffer(self.ergo_bkt_off_buf, light_packed_off, 7);
                                        enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                        enc.setValue(dn_p, 10);
                                        enc.setValue(ml.lut_i8_scale, 11);
                                        enc.dispatchGroups(.{ .width = ml.padded_hidden / 64, .height = max_light_tasks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                        if (use_i8_4tier and max_tail_tasks > 0) {
                                            enc.setPipeline(ep.tfq5_down_nax32_i8.?);
                                            enc.setBuffer(ml.weights_buf, 0, 0);
                                            enc.setBuffer(ml.scales_buf, 0, 1);
                                            enc.setRef(ml.lut_i8, 2);
                                            enc.setBuffer(ml.down_descs_buf, 0, 3);
                                            enc.setBuffer(self.moe_act_buf, 0, 4);
                                            enc.setBuffer(self.moe_act_buf, act_sc_off, 5);
                                            enc.setBuffer(self.ergo_bkt_cnt_buf, 512, 6);
                                            enc.setBuffer(self.ergo_bkt_off_buf, t32_packed_off, 7);
                                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                            enc.setValue(dn_p, 10);
                                            enc.setValue(ml.lut_i8_scale, 11);
                                            enc.dispatchGroups(.{ .width = ml.padded_hidden / 64, .height = max_tail_tasks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

                                            enc.setPipeline(ep.tfq5_down_nax16_i8.?);
                                            enc.setBuffer(ml.weights_buf, 0, 0);
                                            enc.setBuffer(ml.scales_buf, 0, 1);
                                            enc.setRef(ml.lut_i8, 2);
                                            enc.setBuffer(ml.down_descs_buf, 0, 3);
                                            enc.setBuffer(self.moe_act_buf, 0, 4);
                                            enc.setBuffer(self.moe_act_buf, act_sc_off, 5);
                                            enc.setBuffer(self.ergo_bkt_cnt_buf, 768, 6);
                                            enc.setBuffer(self.ergo_bkt_off_buf, t16_packed_off, 7);
                                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                            enc.setValue(dn_p, 10);
                                            enc.setValue(ml.lut_i8_scale, 11);
                                            enc.dispatchGroups(.{ .width = ml.padded_hidden / 64, .height = max_tail_tasks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                        }
                                    } else {
                                        enc.setPipeline(if (use_i8_128) ep.tfq5_down_nax128_i8.? else ep.tfq5_down_nax256_i8.?);
                                        enc.setBuffer(ml.weights_buf, 0, 0);
                                        enc.setBuffer(ml.scales_buf, 0, 1);
                                        enc.setRef(ml.lut_i8, 2);
                                        enc.setBuffer(ml.down_descs_buf, 0, 3);
                                        enc.setBuffer(self.moe_act_buf, 0, 4);
                                        enc.setBuffer(self.moe_act_buf, act_sc_off, 5);
                                        enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 6);
                                        enc.setBuffer(self.ergo_bkt_off_buf, 0, 7);
                                        enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                        enc.setValue(dn_p, 10);
                                        enc.setValue(ml.lut_i8_scale, 11);
                                        enc.dispatchGroups(.{ .width = ml.padded_hidden / 64, .height = max_tasks, .depth = 1 }, .{ .width = if (use_i8_128) 128 else 256, .height = 1, .depth = 1 });
                                    }
                                    enc.barrier();

                                    enc.setPipeline(ep.tfq5_down_post_fwht_norm_bf16_bucketed.?);
                                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                                    enc.setBuffer(ml.su_sv_buf, 0, 1);
                                    enc.setBuffer(ml.down_descs_buf, 0, 2);
                                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                                    enc.setRef(el.expert_output_norm, 4);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 5);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 6);
                                    enc.setValue(dn_p, 7);
                                    enc.dispatchGroups(.{ .width = total_slots_u, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                    enc.barrier();
                                    used_fused_norm_bf16 = true;
                                } else if (use_tfq5_nax128) {
                                    enc.setPipeline(tp5.moe_pre_fwht_x_packed_bf16);
                                    enc.setBuffer(ml.su_sv_buf, 0, 0);
                                    enc.setBuffer(ml.up_descs_buf, 0, 1);
                                    enc.setBuffer(self.normed_buf, 0, 2);
                                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 4);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 5);
                                    enc.setValue(up_p, 6);
                                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = (total_slots_u + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                    enc.barrier();

                                    enc.setPipeline(ep.tfq5_up_nax128.?);
                                    enc.setBuffer(ml.weights_buf, 0, 0);
                                    enc.setBuffer(ml.scales_buf, 0, 1);
                                    enc.setRef(ml.lut_fp16, 2);
                                    enc.setBuffer(ml.up_descs_buf, 0, 3);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 5);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 6);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 7);
                                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 8);
                                    enc.setValue(up_p, 9);
                                    enc.dispatchGroups(.{ .width = ml.padded_inter / 64, .height = max_tasks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                    enc.barrier();

                                    enc.setPipeline(ep.tfq5_up_post_fwht.?);
                                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                                    enc.setBuffer(ml.su_sv_buf, 0, 1);
                                    enc.setBuffer(ml.up_descs_buf, 0, 2);
                                    enc.setBuffer(ml.down_descs_buf, 0, 3);
                                    enc.setBuffer(self.moe_inds_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                                    enc.setBuffer(self.moe_act_buf, 0, 6);
                                    enc.setValue(up_p, 7);
                                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = (total_slots_u + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                    enc.barrier();

                                    enc.setPipeline(ep.tfq5_down_nax128.?);
                                    enc.setBuffer(ml.weights_buf, 0, 0);
                                    enc.setBuffer(ml.scales_buf, 0, 1);
                                    enc.setRef(ml.lut_fp16, 2);
                                    enc.setBuffer(ml.down_descs_buf, 0, 3);
                                    enc.setBuffer(self.moe_act_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 5);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 6);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 7);
                                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 8);
                                    enc.setValue(dn_p, 9);
                                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 64, .height = max_tasks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                    enc.barrier();

                                    // 1-pass register-resident FWHT-128 + sv + inv_rms + expert_output_norm -> bfloat into ergo_moe_xrot_buf
                                    enc.setPipeline(ep.tfq5_down_post_fwht_norm_bf16.?);
                                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                                    enc.setBuffer(ml.su_sv_buf, 0, 1);
                                    enc.setBuffer(ml.down_descs_buf, 0, 2);
                                    enc.setBuffer(self.moe_inds_buf, 0, 3);
                                    enc.setRef(el.expert_output_norm, 4);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 5);
                                    enc.setValue(dn_p, 6);
                                    enc.dispatchGroups(.{ .width = total_slots_u, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                    enc.barrier();
                                    used_fused_norm_bf16 = true;
                                } else {
                                    enc.setPipeline(ep.tfq5_up_nax.?);
                                    enc.setBuffer(ml.weights_buf, 0, 0);
                                    enc.setBuffer(ml.scales_buf, 0, 1);
                                    enc.setBuffer(ml.su_sv_buf, 0, 2);
                                    enc.setRef(ml.lut_fp16, 3);
                                    enc.setBuffer(ml.up_descs_buf, 0, 4);
                                    enc.setBuffer(ml.down_descs_buf, 0, 5);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 6);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 7);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 8);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 9);
                                    enc.setBuffer(self.moe_act_buf, 0, 10);
                                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 11);
                                    enc.setValue(up_p, 12);
                                    enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = max_tasks, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                    enc.barrier();

                                    enc.setPipeline(ep.tfq5_down_nax.?);
                                    enc.setBuffer(ml.weights_buf, 0, 0);
                                    enc.setBuffer(ml.scales_buf, 0, 1);
                                    enc.setBuffer(ml.su_sv_buf, 0, 2);
                                    enc.setRef(ml.lut_fp16, 3);
                                    enc.setBuffer(ml.down_descs_buf, 0, 4);
                                    enc.setBuffer(ml.down_descs_buf, 0, 5);
                                    enc.setBuffer(self.moe_act_buf, 0, 6);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 7);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 8);
                                    enc.setBuffer(self.ergo_bkt_slots_buf, 0, 9);
                                    enc.setBuffer(self.moe_act_buf, 0, 10);
                                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 11);
                                    enc.setValue(dn_p, 12);
                                    enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = max_tasks, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                    enc.barrier();
                                }
                            } else {
                                enc.setPipeline(tp5.moe_up_r6_batched);
                                enc.setBuffer(ml.weights_buf, 0, 0);
                                enc.setBuffer(ml.scales_buf, 0, 1);
                                enc.setBuffer(ml.su_sv_buf, 0, 2);
                                enc.setRef(ml.lut_fp16, 3);
                                enc.setBuffer(ml.up_descs_buf, 0, 4);
                                enc.setBuffer(ml.down_descs_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 6);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 7);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 8);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 9);
                                enc.setBuffer(self.moe_act_buf, 0, 10);
                                enc.setValue(up_p, 11);
                                enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = max_tasks, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();

                                enc.setPipeline(tp5.moe_down_r6_batched);
                                enc.setBuffer(ml.weights_buf, 0, 0);
                                enc.setBuffer(ml.scales_buf, 0, 1);
                                enc.setBuffer(ml.su_sv_buf, 0, 2);
                                enc.setRef(ml.lut_fp16, 3);
                                enc.setBuffer(ml.down_descs_buf, 0, 4);
                                enc.setBuffer(self.moe_act_buf, 0, 5);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 6);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 7);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 8);
                                enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                                enc.setValue(dn_p, 10);
                                enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = max_tasks, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            }
                        } else {
                            enc.setPipeline(tp5.moe_up_r6_fused_rot);
                            enc.setBuffer(ml.weights_buf, 0, 0);
                            enc.setBuffer(ml.scales_buf, 0, 1);
                            enc.setBuffer(ml.su_sv_buf, 0, 2);
                            enc.setRef(ml.lut_fp16, 3);
                            enc.setBuffer(ml.up_descs_buf, 0, 4);
                            enc.setBuffer(ml.down_descs_buf, 0, 5);
                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 6);
                            enc.setBuffer(self.moe_inds_buf, 0, 7);
                            enc.setBuffer(self.moe_act_buf, 0, 8);
                            enc.setValue(up_p, 9);
                            enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = cur_rows }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            enc.setPipeline(tp5.moe_down_r6_rot_f32);
                            enc.setBuffer(ml.weights_buf, 0, 0);
                            enc.setBuffer(ml.scales_buf, 0, 1);
                            enc.setBuffer(ml.su_sv_buf, 0, 2);
                            enc.setRef(ml.lut_fp16, 3);
                            enc.setBuffer(ml.down_descs_buf, 0, 4);
                            enc.setBuffer(self.moe_act_buf, 0, 5);
                            enc.setBuffer(self.moe_inds_buf, 0, 6);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 7);
                            enc.setValue(dn_p, 8);
                            enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = cur_rows }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    } else {
                        enc.setPipeline(tp5.moe_up_relu2_bf16);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.up_descs_buf, 0, 6);
                        enc.setBuffer(self.normed_buf, 0, 7);
                        enc.setBuffer(self.moe_inds_buf, 0, 8);
                        enc.setBuffer(self.moe_act_buf, 0, 9);
                        enc.setValue(up_p, 10);
                        enc.dispatchGroups(.{ .width = ml.padded_inter / 128, .height = c.num_experts_per_tok, .depth = cur_rows }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(tp5.moe_down_f32);
                        enc.setBuffer(ml.weights_buf, 0, 0);
                        enc.setBuffer(ml.scales_buf, 0, 1);
                        enc.setBuffer(ml.su_sv_buf, 0, 2);
                        enc.setRef(ml.lut_fp16, 3);
                        enc.setBuffer(ml.rb_rates_buf, 0, 4);
                        enc.setBuffer(ml.rb_woffs_buf, 0, 5);
                        enc.setBuffer(ml.down_descs_buf, 0, 6);
                        enc.setBuffer(self.moe_act_buf, 0, 7);
                        enc.setBuffer(self.moe_inds_buf, 0, 8);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 9);
                        enc.setValue(dn_p, 10);
                        enc.dispatchGroups(.{ .width = ml.padded_hidden / 128, .height = c.num_experts_per_tok, .depth = cur_rows }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    const post_ffn_i8_pre = (H == 8192) and (li + 2 < c.num_layers) and
                        (self.w.layers[li + 1].ergo.wqkv == .q8) and self.wantQ8PrefillI8(cur_rows, self.w.layers[li + 1].ergo.wqkv.q8);
                    const comb_p = ErgoExpertCombineParams{
                        .rows = cur_rows,
                        .hidden = H,
                        .top_k = @intCast(c.num_experts_per_tok),
                        .eps = c.rms_eps,
                    };
                    if (used_fused_norm_bf16) {
                        if (H == 8192 and !post_ffn_i8_pre and std.c.getenv("ERGO_NO_FUSED_WSUM") == null) {
                            fuse_wsum_into_res = true;
                        } else {
                            enc.setPipeline(ep.expert_wsum_bf16);
                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 0);
                            enc.setBuffer(self.moe_weights_buf, 0, 1);
                            enc.setBuffer(self.delta_buf, 0, 2);
                            enc.setValue(comb_p, 3);
                            enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    } else {
                        enc.setPipeline(ep.expert_inv_rms_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                        enc.setValue(comb_p, 2);
                        enc.dispatchGroups(.{ .width = c.num_experts_per_tok, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        if (cur_rows >= 4 and H == 8192 and !post_ffn_i8_pre and std.c.getenv("ERGO_NO_FUSED_WSUM_F32") == null) {
                            fuse_wsum_f32_into_res = true;
                        } else {
                            enc.setPipeline(ep.expert_wsum_f32);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                            enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.moe_weights_buf, 0, 3);
                            enc.setRef(el.expert_output_norm, 4);
                            enc.setBuffer(self.delta_buf, 0, 5);
                            enc.setValue(comb_p, 6);
                            enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    }
                } else if (el.fitq_moe) |fl| {
                    const fp = self.p.fitq.?;
                    const dummy = self.w.fitq_store.?.dummyRef();
                    const top_k: u32 = @intCast(c.num_experts_per_tok);
                    const inter: u32 = fl.moe_inter;
                    const total_slots: u32 = cur_rows * top_k;
                    const up_shared_x: u32 = if (fl.up_sign_in != null) 1 else 0;
                    const use_fast_moe = (fp.fast != null) and (fl.up_sign_in != null) and
                        (fl.up_rot_in == 1024) and (fl.up_rot_out == 128) and
                        (fl.down_rot_in == 1024) and (fl.down_rot_out == 128) and
                        ((H & 1023) == 0) and ((inter & 1023) == 0) and (c.n_routed_experts <= 256);

                    if (use_fast_moe) {
                        const ff = fp.fast.?;
                        const usign = fl.up_sign_in.?;
                        const tstride = self.fitq_task_stride;

                        if (cur_rows == 1) {
                            const sk_up: u32 = 16;
                            const sk_dn: u32 = 8;
                            // 1. 1-barrier 1024-pt RHT_in -> F32 + up_blk_sums
                            enc.setPipeline(ff.rht_in_f32);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(usign, 1);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = 1, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                            enc.dispatchGroups(.{ .width = H / 1024, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 2. Zero-Divergence Row16 Split-K MoE Up (t3/t3p5/t4/t5 concurrently!)
                            const up_p = FitqFastMoeParams{ .rows = 1, .top_k = top_k, .n = inter, .k = H, .split_k = sk_up, .shared_x = 1, .eps = c.rms_eps, .task_stride = tstride };
                            for (0..4) |qi| {
                                if ((fl.up_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                enc.setPipeline(ff.moe_r1[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.fitq_x_f32_buf, 0, 3);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 4);
                                enc.setValue(up_p, 5);
                                enc.dispatchGroups(.{ .width = inter / 128, .height = sk_up, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            // 3. Fused Up Reduce + 128-pt RHT_out + ReLU^2 + Down 1024-pt RHT_in + dn_blk_sums!
                            enc.setPipeline(ff.moe_up_post_f32);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setRef(fl.signs_buf, 1);
                            enc.setBuffer(fl.up_descs, 0, 2);
                            enc.setBuffer(fl.down_descs, 0, 3);
                            enc.setBuffer(self.moe_inds_buf, 0, 4);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 7);
                            enc.setBuffer(self.fitq_y_f32_buf, 0, 8);
                            enc.setBuffer(self.moe_act_buf, 0, 9);
                            enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 10);
                            enc.setValue(up_p, 11);
                            enc.dispatchGroups(.{ .width = inter / 1024, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 4. Zero-Divergence Row16 Split-K MoE Down (t3/t3p5/t4/t5 concurrently!)
                            const dn_p = FitqFastMoeParams{ .rows = 1, .top_k = top_k, .n = H, .k = inter, .split_k = sk_dn, .shared_x = 0, .eps = c.rms_eps, .task_stride = tstride };
                            for (0..4) |qi| {
                                if ((fl.down_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                enc.setPipeline(ff.moe_r1[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.down_descs, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 4);
                                enc.setValue(dn_p, 5);
                                enc.dispatchGroups(.{ .width = H / 128, .height = sk_dn, .depth = top_k }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            // 5. High-occupancy 512-TG Down Reduce + 128-pt RHT_out -> ergo_expert_f32_buf!
                            enc.setPipeline(ff.moe_down_reduce_rht_128);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setBuffer(fl.down_descs, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 3);
                            enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 4);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                            enc.setValue(dn_p, 6);
                            enc.dispatchGroups(.{ .width = H / 128, .height = top_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 6. Per-expert inv_rms -> fuse_wsum_f32_into_res handles wsum + shared + residual!
                            const comb_p = ErgoExpertCombineParams{ .rows = 1, .hidden = H, .top_k = top_k, .eps = c.rms_eps };
                            enc.setPipeline(ep.expert_inv_rms_f32);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                            enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                            enc.setValue(comb_p, 2);
                            enc.dispatchGroups(.{ .width = top_k, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                            if (H == 8192) {
                                fuse_wsum_f32_into_res = true;
                            } else {
                                enc.setPipeline(ep.expert_wsum_f32);
                                enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                                enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.moe_weights_buf, 0, 3);
                                enc.setRef(el.expert_output_norm, 4);
                                enc.setBuffer(self.delta_buf, 0, 5);
                                enc.setValue(comb_p, 6);
                                enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            }
                        } else if (cur_rows <= 16) {
                            const sk_up: u32 = 8;
                            const sk_dn: u32 = 4;
                            const max_t: u32 = @min(tstride, @min(total_slots, @as(u32, @intCast(c.n_routed_experts))));
                            // 1. Overlapped RHT_in + Dual-Queue Expert Bucket!
                            enc.setPipeline(ff.rht_in_f32);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(usign, 1);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = cur_rows, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                            enc.dispatchGroups(.{ .width = H / 1024, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                            enc.setPipeline(ff.moe_bucket_dual);
                            enc.setBuffer(self.moe_inds_buf, 0, 0);
                            enc.setBuffer(fl.up_descs, 0, 1);
                            enc.setBuffer(fl.down_descs, 0, 2);
                            enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                            enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                            enc.setValue(FitqBucketParams{ .total_slots = total_slots, .n_experts = @intCast(c.n_routed_experts), .chunk_m = 8, .task_stride = tstride }, 6);
                            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 2. Bucketed Multi-Row Row16 Split-K Up!
                            const up_p = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = inter, .k = H, .split_k = sk_up, .shared_x = 1, .eps = c.rms_eps, .task_stride = tstride };
                            for (0..4) |qi| {
                                if ((fl.up_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                enc.setPipeline(ff.moe_bsk_up[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                enc.setValue(up_p, 7);
                                enc.dispatchGroups(.{ .width = inter / 128, .height = max_t, .depth = sk_up }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            // 3. Fused Up Reduce + ReLU^2 + Down RHT_in!
                            enc.setPipeline(ff.moe_up_post_f32);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setRef(fl.signs_buf, 1);
                            enc.setBuffer(fl.up_descs, 0, 2);
                            enc.setBuffer(fl.down_descs, 0, 3);
                            enc.setBuffer(self.moe_inds_buf, 0, 4);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 7);
                            enc.setBuffer(self.fitq_y_f32_buf, 0, 8);
                            enc.setBuffer(self.moe_act_buf, 0, 9);
                            enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 10);
                            enc.setValue(up_p, 11);
                            enc.dispatchGroups(.{ .width = inter / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 4. Bucketed Multi-Row Row16 Split-K Down!
                            const dn_p = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = H, .k = inter, .split_k = sk_dn, .shared_x = 0, .eps = c.rms_eps, .task_stride = tstride };
                            for (0..4) |qi| {
                                if ((fl.down_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                enc.setPipeline(ff.moe_bsk_down[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.down_descs, 0, 1);
                                enc.setBuffer(self.fitq_y_f32_buf, 0, 2);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                                enc.setBuffer(self.ergo_moe_part_buf, 0, 6);
                                enc.setValue(dn_p, 7);
                                enc.dispatchGroups(.{ .width = H / 128, .height = max_t, .depth = sk_dn }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            // 5. High-occupancy Down Reduce + 128-pt RHT_out -> ergo_expert_f32_buf!
                            enc.setPipeline(ff.moe_down_reduce_rht_128);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setBuffer(fl.down_descs, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.ergo_moe_part_buf, 0, 3);
                            enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 4);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 5);
                            enc.setValue(dn_p, 6);
                            enc.dispatchGroups(.{ .width = H / 128, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            enc.barrier();

                            const comb_p = ErgoExpertCombineParams{ .rows = cur_rows, .hidden = H, .top_k = top_k, .eps = c.rms_eps };
                            enc.setPipeline(ep.expert_inv_rms_f32);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                            enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                            enc.setValue(comb_p, 2);
                            enc.dispatchGroups(.{ .width = top_k, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                            if (H == 8192) {
                                fuse_wsum_f32_into_res = true;
                            } else {
                                enc.setPipeline(ep.expert_wsum_f32);
                                enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                                enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.moe_weights_buf, 0, 3);
                                enc.setRef(el.expert_output_norm, 4);
                                enc.setBuffer(self.delta_buf, 0, 5);
                                enc.setValue(comb_p, 6);
                                enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            }
                        } else if (cur_rows >= 128 and inter <= 4096 and H == 8192 and std.c.getenv("ERGO_FITQ_NO_I8_PREFILL") == null and fitqEnvU32("ERGO_FITQ_V14_PP", 1) != 0) {
                            // v14 5-Tier Cost-Optimal Ragged Indirect INT8 NAX MoE Prefill (BM=256/128/64/32/16)
                            // + Zero-Duplicate RHT_in(1024)+I8 + 4.1KB Up Post + Contiguous Down + 1-Pass Register-Resident Down RHT+RMSNorm->BF16!
                            const tstride5: u32 = @max(@as(u32, 256), (total_slots + 191) / 192 + 64);
                            const heavy_min: u32 = fitqEnvU32("ERGO_FITQ_HEAVY_MIN", 193);

                            // 1. Overlapped 5-Tier Bucket + Indirect Args (plus 1-pass RHT_in+I8 only if not already computed by shared_up!)
                            if (!v14_reuse_shared_x_i8) {
                                enc.setPipeline(ff.rht_in_1024_i8);
                                enc.setBuffer(self.normed_buf, 0, 0);
                                enc.setRef(usign, 1);
                                enc.setBuffer(self.fitq_x_bf16_buf, 0, 2);
                                enc.setBuffer(self.fitq_blk_sums_buf, 0, 3);
                                enc.setValue(FitqFastRhtParams{ .rows = cur_rows, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 4);
                                enc.dispatchGroups(.{ .width = cur_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            }

                            enc.setPipeline(ff.moe_bucket_5tier);
                            enc.setBuffer(self.moe_inds_buf, 0, 0);
                            enc.setBuffer(fl.up_descs, 0, 1);
                            enc.setBuffer(fl.down_descs, 0, 2);
                            enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                            enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                            enc.setValue(FitqBucket5Params{
                                .total_slots = total_slots,
                                .n_experts = @intCast(c.n_routed_experts),
                                .heavy_min = heavy_min,
                                .task_stride = tstride5,
                                .up_nx = inter / 64,
                                .dn_nx = H / 64,
                            }, 6);
                            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 2. Gather INT8 X + qstats -> ergo_moe_xrot_buf + fitq_up_bs_packed_buf
                            const up_p_base = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = inter, .k = H, .split_k = 0, .shared_x = 1, .eps = c.rms_eps, .task_stride = tstride5 };
                            enc.setPipeline(ff.moe_gather_x_i8);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 0);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 1);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 2);
                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 3);
                            enc.setBuffer(self.fitq_up_bs_packed_buf, 0, 4);
                            enc.setValue(up_p_base, 5);
                            enc.dispatchGroups(.{ .width = H / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // Now fitq_x_bf16_buf & fitq_blk_sums_buf are free -> run deferred shared_down!
                            if (v14_reuse_shared_x_i8) {
                                self.dispatchQk(&enc, self.proj_big_buf.view(0), el.shared_down, self.sums_buf.view(0), self.moe_shared_out_buf.view(0), cur_rows, 1);
                                enc.barrier();
                            }

                            // 3. 5-Tier Indirect INT8 NAX MoE Up (BM=256/128/64/32/16, contiguous bucket order -> fitq_moe_h_f32_buf!)
                            for (0..4) |qi| {
                                if ((fl.up_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                const tier_psos = [5]mtl.Pipeline{
                                    ff.moe_i8_nax256_f32[qi],
                                    ff.moe_i8_nax128_4sg_f32[qi],
                                    ff.moe_i8_nax64_4sg_f32[qi],
                                    ff.moe_i8_nax32_4sg_f32[qi],
                                    ff.moe_i8_nax16_4sg_f32[qi],
                                };
                                const tier_tgw = [5]u32{ 256, 128, 128, 128, 128 };
                                for (0..5) |ti| {
                                    const qidx: u32 = @intCast(ti * 4 + qi);
                                    var up_p = up_p_base;
                                    up_p.split_k = qidx;
                                    enc.setPipeline(tier_psos[ti]);
                                    enc.setRef(fl.layer_buf, 0);
                                    enc.setBuffer(fl.up_descs, 0, 1);
                                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 2);
                                    enc.setBuffer(self.fitq_up_bs_packed_buf, 0, 3);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 5);
                                    enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 6);
                                    enc.setValue(up_p, 7);
                                    enc.dispatchGroupsIndirect(self.ergo_bkt_cnt_buf, 256 + @as(usize, qidx) * 16, .{ .width = tier_tgw[ti], .height = 1, .depth = 1 });
                                }
                            }
                            enc.barrier();

                            // 4. Low-Smem (4.1 KiB) Fused RHT_out(128) + ReLU^2 + Down RHT_in(1024) -> INT8 act + dn_qstats!
                            enc.setPipeline(ff.moe_up_post_nax_i8_v14);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setRef(fl.signs_buf, 1);
                            enc.setBuffer(fl.up_descs, 0, 2);
                            enc.setBuffer(fl.down_descs, 0, 3);
                            enc.setBuffer(self.moe_inds_buf, 0, 4);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                            enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 6);
                            enc.setBuffer(self.moe_act_buf, 0, 7);
                            enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 8);
                            enc.setValue(up_p_base, 9);
                            enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 5. 5-Tier Indirect INT8 NAX MoE Down (Contiguous Bucket Order -> ZERO random scatter in NAX!)
                            const dn_p_base = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = H, .k = inter, .split_k = 0, .shared_x = 0, .eps = c.rms_eps, .task_stride = tstride5 };
                            for (0..4) |qi| {
                                if ((fl.down_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                const tier_psos = [5]mtl.Pipeline{
                                    ff.moe_i8_nax256_f32[qi],
                                    ff.moe_i8_nax128_4sg_f32[qi],
                                    ff.moe_i8_nax64_4sg_f32[qi],
                                    ff.moe_i8_nax32_4sg_f32[qi],
                                    ff.moe_i8_nax16_4sg_f32[qi],
                                };
                                const tier_tgw = [5]u32{ 256, 128, 128, 128, 128 };
                                for (0..5) |ti| {
                                    const qidx: u32 = @intCast(20 + ti * 4 + qi);
                                    var dn_p = dn_p_base;
                                    dn_p.split_k = qidx;
                                    enc.setPipeline(tier_psos[ti]);
                                    enc.setRef(fl.layer_buf, 0);
                                    enc.setBuffer(fl.down_descs, 0, 1);
                                    enc.setBuffer(self.moe_act_buf, 0, 2);
                                    enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 3);
                                    enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 4);
                                    enc.setBuffer(self.ergo_bkt_off_buf, 0, 5);
                                    enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 6);
                                    enc.setValue(dn_p, 7);
                                    enc.dispatchGroupsIndirect(self.ergo_bkt_cnt_buf, 256 + @as(usize, qidx) * 16, .{ .width = tier_tgw[ti], .height = 1, .depth = 1 });
                                }
                            }
                            enc.barrier();

                            // 6. 1-Pass Register-Resident Down RHT_out(128) + RMSNorm + expert_norm_scale -> BF16 scatter into ergo_moe_xrot_buf!
                            enc.setPipeline(ff.moe_down_nax_rht_norm_bf16_bkt);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setBuffer(fl.down_descs, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 3);
                            enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 4);
                            enc.setRef(el.expert_output_norm, 5);
                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 6);
                            enc.setValue(dn_p_base, 7);
                            enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                            fuse_wsum_into_res = true;
                        } else if (cur_rows >= 128 and inter <= 4096 and std.c.getenv("ERGO_FITQ_NO_I8_PREFILL") == null) {
                            // v4 INT8 x INT8 -> INT32 Apple M5 NAX Bucketed MoE Prefill!
                            const cm: u32 = if (std.c.getenv("ERGO_FITQ_MOE_CM")) |v| (blk: { const x = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 64; break :blk if (x >= 128) @as(u32, 128) else if (x >= 64) @as(u32, 64) else @as(u32, 32); }) else if (cur_rows >= 1536) @as(u32, 128) else if (cur_rows >= 768) @as(u32, 64) else @as(u32, 32);
                            const max_t: u32 = @min(tstride, @as(u32, @intCast(c.n_routed_experts)) + (total_slots + cm - 1) / cm);
                            // 1. Overlapped RHT_in (F32) + Dual-Queue Expert Bucket!
                            enc.setPipeline(ff.rht_in_f32);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(usign, 1);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = cur_rows, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                            enc.dispatchGroups(.{ .width = H / 1024, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                            enc.setPipeline(ff.moe_bucket_dual);
                            enc.setBuffer(self.moe_inds_buf, 0, 0);
                            enc.setBuffer(fl.up_descs, 0, 1);
                            enc.setBuffer(fl.down_descs, 0, 2);
                            enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                            enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                            enc.setValue(FitqBucketParams{ .total_slots = total_slots, .n_experts = @intCast(c.n_routed_experts), .chunk_m = cm, .task_stride = tstride }, 6);
                            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 2. Per-row FP32 -> INT8 quantization -> fitq_x_bf16_buf (int8_t) + fitq_blk_sums_buf (float2)
                            enc.setPipeline(ff.quant_f32_to_i8);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 0);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 1);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 2);
                            enc.setValue(FitqDenseParams{ .rows = cur_rows, .n = inter, .k = H, .w = 0, .code_id = 0, .split_k = 1, .unit = 1.0, .rot_out = 128 }, 3);
                            enc.dispatchGroups(.{ .width = cur_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 3. Vectorized INT8 Gather -> ergo_moe_xrot_buf (1 byte/elem!) + fitq_up_bs_packed_buf (float2)
                            const up_p = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = inter, .k = H, .split_k = 1, .shared_x = 1, .eps = c.rms_eps, .task_stride = tstride };
                            enc.setPipeline(ff.moe_gather_x_i8);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 0);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 1);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 2);
                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 3);
                            enc.setBuffer(self.fitq_up_bs_packed_buf, 0, 4);
                            enc.setValue(up_p, 5);
                            enc.dispatchGroups(.{ .width = H / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 4. Bucketed INT8 x INT8 -> INT32 M5 NAX MoE Up (t3/t3p5/t4/t5 concurrently!)
                            for (0..4) |qi| {
                                if ((fl.up_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                enc.setPipeline(if (cm == 128) ff.moe_up_i8_nax128[qi] else if (cm == 64) ff.moe_up_i8_nax64[qi] else ff.moe_up_i8_nax32[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 2);
                                enc.setBuffer(self.fitq_up_bs_packed_buf, 0, 3);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 4);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 5);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 6);
                                enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 7);
                                enc.setValue(up_p, 8);
                                enc.dispatchGroups(.{ .width = inter / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            // 5. Fused 128-pt RHT_out + ReLU^2 + 1024-pt Down RHT_in -> Per-Row INT8 act + dn_qstats!
                            enc.setPipeline(ff.moe_up_post_nax_i8);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setRef(fl.signs_buf, 1);
                            enc.setBuffer(fl.up_descs, 0, 2);
                            enc.setBuffer(fl.down_descs, 0, 3);
                            enc.setBuffer(self.moe_inds_buf, 0, 4);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                            enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 6);
                            enc.setBuffer(self.moe_act_buf, 0, 7); // int8_t!
                            enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 8); // float2(scale, sum_i8)
                            enc.setValue(up_p, 9);
                            enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 6. Bucketed INT8 x INT8 -> INT32 M5 NAX MoE Down!
                            const dn_p = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = H, .k = inter, .split_k = 1, .shared_x = 0, .eps = c.rms_eps, .task_stride = tstride };
                            for (0..4) |qi| {
                                if ((fl.down_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                enc.setPipeline(if (cm == 128) ff.moe_down_i8_nax128[qi] else if (cm == 64) ff.moe_down_i8_nax64[qi] else ff.moe_down_i8_nax32[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.down_descs, 0, 1);
                                enc.setBuffer(self.moe_act_buf, 0, 2);
                                enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 3);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 4);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 5);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 6);
                                enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 7);
                                enc.setValue(dn_p, 8);
                                enc.dispatchGroups(.{ .width = H / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            // 7. Fused Down 128-pt RHT_out + Per-Expert inv_rms -> fuse_wsum_f32_into_res!
                            enc.setPipeline(ff.moe_down_nax_rht_inv_rms);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setBuffer(fl.down_descs, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 3);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 4);
                            enc.setBuffer(self.ergo_inv_rms_buf, 0, 5);
                            enc.setValue(dn_p, 6);
                            enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                            if (H == 8192) {
                                fuse_wsum_f32_into_res = true;
                            } else {
                                const comb_p = ErgoExpertCombineParams{ .rows = cur_rows, .hidden = H, .top_k = top_k, .eps = c.rms_eps };
                                enc.setPipeline(ep.expert_wsum_f32);
                                enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                                enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.moe_weights_buf, 0, 3);
                                enc.setRef(el.expert_output_norm, 4);
                                enc.setBuffer(self.delta_buf, 0, 5);
                                enc.setValue(comb_p, 6);
                                enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            }
                        } else {
                            // cur_rows == 17..127 (or ERGO_FITQ_NO_I8_PREFILL): BF16 Bucketed M5 NAX MoE Prefill!
                            const cm: u32 = if (cur_rows >= 768) 64 else 32;
                            const max_t: u32 = @min(tstride, @as(u32, @intCast(c.n_routed_experts)) + (total_slots + cm - 1) / cm);
                            // 1. Overlapped RHT_in (BF16) + Dual-Queue Expert Bucket!
                            enc.setPipeline(ff.rht_in_bf16);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(usign, 1);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 3);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 4);
                            enc.setValue(FitqFastRhtParams{ .rows = cur_rows, .dim = H, .has_sign = 1, .apply_relu2 = 0, .add_res = 0, .split_k = 1, .code_id = 0, .unit = 1.0 }, 5);
                            enc.dispatchGroups(.{ .width = H / 1024, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

                            enc.setPipeline(ff.moe_bucket_dual);
                            enc.setBuffer(self.moe_inds_buf, 0, 0);
                            enc.setBuffer(fl.up_descs, 0, 1);
                            enc.setBuffer(fl.down_descs, 0, 2);
                            enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 3);
                            enc.setBuffer(self.ergo_bkt_off_buf, 0, 4);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                            enc.setValue(FitqBucketParams{ .total_slots = total_slots, .n_experts = @intCast(c.n_routed_experts), .chunk_m = cm, .task_stride = tstride }, 6);
                            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 2. Gather contiguous bucketed X_rot_bf16 -> ergo_moe_xrot_buf
                            const up_p = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = inter, .k = H, .split_k = 1, .shared_x = 1, .eps = c.rms_eps, .task_stride = tstride };
                            enc.setPipeline(ff.moe_gather_x_bf16);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 0);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 1);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 2);
                            enc.setBuffer(self.ergo_moe_xrot_buf, 0, 3);
                            enc.setBuffer(self.fitq_up_bs_packed_buf, 0, 4);
                            enc.setValue(up_p, 5);
                            enc.dispatchGroups(.{ .width = H / 256, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 3. Bucketed M5 NAX MoE Up (t3/t3p5/t4/t5 concurrently -> fitq_moe_h_f32_buf)!
                            for (0..4) |qi| {
                                if ((fl.up_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                enc.setPipeline(if (cm == 64) ff.moe_up_nax64[qi] else ff.moe_up_nax32[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.up_descs, 0, 1);
                                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 2);
                                enc.setBuffer(self.fitq_up_bs_packed_buf, 0, 3);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 4);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 5);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 6);
                                enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 7);
                                enc.setValue(up_p, 8);
                                enc.dispatchGroups(.{ .width = inter / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            // 4. Fused Bucketed Up RHT_out + ReLU^2 + Down RHT_in -> moe_act_buf (BF16) + dn_blk_sums!
                            enc.setPipeline(ff.moe_up_post_nax_bf16);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setRef(fl.signs_buf, 1);
                            enc.setBuffer(fl.up_descs, 0, 2);
                            enc.setBuffer(fl.down_descs, 0, 3);
                            enc.setBuffer(self.moe_inds_buf, 0, 4);
                            enc.setBuffer(self.ergo_bkt_slots_buf, 0, 5);
                            enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 6);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 7);
                            enc.setBuffer(self.fitq_y_f32_buf, 0, 8);
                            enc.setBuffer(self.moe_act_buf, 0, 9);
                            enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 10);
                            enc.setValue(up_p, 11);
                            enc.dispatchGroups(.{ .width = inter / 1024, .height = total_slots, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            // 5. Bucketed M5 NAX MoE Down (scatters directly to slot order in fitq_moe_h_f32_buf)!
                            const dn_p = FitqFastMoeParams{ .rows = cur_rows, .top_k = top_k, .n = H, .k = inter, .split_k = 1, .shared_x = 0, .eps = c.rms_eps, .task_stride = tstride };
                            for (0..4) |qi| {
                                if ((fl.down_code_mask & (@as(u8, 1) << @intCast(qi))) == 0) continue;
                                enc.setPipeline(if (cm == 64) ff.moe_down_nax64[qi] else ff.moe_down_nax32[qi]);
                                enc.setRef(fl.layer_buf, 0);
                                enc.setBuffer(fl.down_descs, 0, 1);
                                enc.setBuffer(self.moe_act_buf, 0, 2);
                                enc.setBuffer(self.fitq_dn_blk_sums_buf, 0, 3);
                                enc.setBuffer(self.ergo_bkt_cnt_buf, 0, 4);
                                enc.setBuffer(self.ergo_bkt_off_buf, 0, 5);
                                enc.setBuffer(self.ergo_bkt_slots_buf, 0, 6);
                                enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 7);
                                enc.setValue(dn_p, 8);
                                enc.dispatchGroups(.{ .width = H / 64, .height = max_t, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            }
                            enc.barrier();

                            // 6. Fused Down RHT_out + inv_rms (total_slots >= 136 -> full GPU saturation!)
                            enc.setPipeline(ff.moe_down_nax_rht_inv_rms);
                            enc.setRef(fl.layer_buf, 0);
                            enc.setBuffer(fl.down_descs, 0, 1);
                            enc.setBuffer(self.moe_inds_buf, 0, 2);
                            enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 3);
                            enc.setBuffer(self.ergo_expert_f32_buf, 0, 4);
                            enc.setBuffer(self.ergo_inv_rms_buf, 0, 5);
                            enc.setValue(dn_p, 6);
                            enc.dispatchGroups(.{ .width = total_slots, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                            if (H == 8192) {
                                fuse_wsum_f32_into_res = true;
                            } else {
                                const comb_p = ErgoExpertCombineParams{ .rows = cur_rows, .hidden = H, .top_k = top_k, .eps = c.rms_eps };
                                enc.setPipeline(ep.expert_wsum_f32);
                                enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                                enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                                enc.setBuffer(self.moe_inds_buf, 0, 2);
                                enc.setBuffer(self.moe_weights_buf, 0, 3);
                                enc.setRef(el.expert_output_norm, 4);
                                enc.setBuffer(self.delta_buf, 0, 5);
                                enc.setValue(comb_p, 6);
                                enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            }
                        }
                    } else {
                        // Reference scalar FITQ MoE fallback
                        if (fl.up_sign_in) |usign| {
                            const rblk = if (fl.up_rot_in > 1) fl.up_rot_in else 1;
                            enc.setPipeline(fp.rht_in_bf16);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(usign, 1);
                            enc.setBuffer(self.fitq_x_f32_buf, 0, 2);
                            enc.setValue(FitqRhtParams{
                                .rows = cur_rows,
                                .dim = H,
                                .block = rblk,
                                .has_sign = if (fl.up_rot_in > 1) 1 else 0,
                                .apply_relu2 = 0,
                                .add_res = 0,
                            }, 3);
                            enc.dispatchGroups(.{ .width = H / rblk, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();
                        }

                        const up_mp = FitqMoeParams{ .rows = cur_rows, .top_k = top_k, .n = inter, .k = H, .shared_x = up_shared_x, .apply_relu2 = 0 };
                        enc.setPipeline(fp.moe_matmul_packed);
                        enc.setRef(fl.layer_buf, 0);
                        enc.setBuffer(fl.up_descs, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.fitq_x_f32_buf, 0, 3);
                        enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 4);
                        enc.setValue(up_mp, 5);
                        enc.dispatchGroups(.{ .width = inter / 16, .height = top_k, .depth = cur_rows }, .{ .width = 16, .height = 4, .depth = 1 });
                        enc.barrier();

                        const up_ro_p = FitqMoeParams{ .rows = cur_rows, .top_k = top_k, .n = inter, .k = H, .shared_x = 0, .apply_relu2 = 1 };
                        enc.setPipeline(fp.moe_rht_out);
                        enc.setRef(fl.layer_buf, 0);
                        enc.setBuffer(fl.up_descs, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 3);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 4);
                        enc.setValue(up_ro_p, 5);
                        enc.dispatchGroups(.{ .width = inter / fl.up_rot_out, .height = top_k, .depth = cur_rows }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        const dn_ri_p = FitqMoeParams{ .rows = cur_rows, .top_k = top_k, .n = H, .k = inter, .shared_x = 0, .apply_relu2 = 0 };
                        enc.setPipeline(fp.moe_rht_in);
                        enc.setRef(fl.signs_buf, 0);
                        enc.setBuffer(fl.down_descs, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.fitq_y_f32_buf, 0, 3);
                        enc.setBuffer(self.fitq_x_f32_buf, 0, 4);
                        enc.setValue(dn_ri_p, 5);
                        enc.dispatchGroups(.{ .width = inter / fl.down_rot_in, .height = top_k, .depth = cur_rows }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(fp.moe_matmul_packed);
                        enc.setRef(fl.layer_buf, 0);
                        enc.setBuffer(fl.down_descs, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.fitq_x_f32_buf, 0, 3);
                        enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 4);
                        enc.setValue(dn_ri_p, 5);
                        enc.dispatchGroups(.{ .width = H / 16, .height = top_k, .depth = cur_rows }, .{ .width = 16, .height = 4, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(fp.moe_rht_out);
                        enc.setRef(fl.layer_buf, 0);
                        enc.setBuffer(fl.down_descs, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.fitq_moe_h_f32_buf, 0, 3);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 4);
                        enc.setValue(dn_ri_p, 5);
                        enc.dispatchGroups(.{ .width = H / fl.down_rot_out, .height = top_k, .depth = cur_rows }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        _ = dummy;
                        const comb_p = ErgoExpertCombineParams{
                            .rows = cur_rows,
                            .hidden = H,
                            .top_k = top_k,
                            .eps = c.rms_eps,
                        };
                        enc.setPipeline(ep.expert_inv_rms_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                        enc.setValue(comb_p, 2);
                        enc.dispatchGroups(.{ .width = top_k, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(ep.expert_wsum_f32);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.ergo_inv_rms_buf, 0, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_weights_buf, 0, 3);
                        enc.setRef(el.expert_output_norm, 4);
                        enc.setBuffer(self.delta_buf, 0, 5);
                        enc.setValue(comb_p, 6);
                        enc.dispatchGroups(.{ .width = (H + 255) / 256, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                }
                } // end !can_fitq_overlap
            }

            // 2d. Fused Sublayer Boundary 2 (optional shared RMSNorm+add -> post_ffn_norm -> spherical residual -> next_norm [+ fused INT8 / FITQ RHT!])
            const has_next: bool = (li + 1 < c.num_layers) or want_logits;
            const next_w_ref = if (li + 1 < c.num_layers) self.w.layers[li + 1].ergo.attention_norm else self.w.final_norm;
            const post_ffn_i8 = (H == 8192) and (li + 2 < c.num_layers) and
                (self.w.layers[li + 1].ergo.wqkv == .q8) and self.wantQ8PrefillI8(cur_rows, self.w.layers[li + 1].ergo.wqkv.q8);
            const post_ffn_fitq_sign: ?BufferRef = if (fitq_fuse_rht and H == 8192 and cur_rows <= 16 and has_next and !post_ffn_i8) blk_ns: {
                if (li + 1 < c.num_layers) {
                    const nw = self.w.layers[li + 1].ergo.wqkv;
                    break :blk_ns if (nw == .fitq and nw.fitq.rot_in == 1024) nw.fitq.sign_in else null;
                }
                if (want_logits and (all_row_logits or cur_rows == 1)) {
                    break :blk_ns if (self.w.lm_head == .fitq and self.w.lm_head.fitq.rot_in == 1024) self.w.lm_head.fitq.sign_in else null;
                }
                break :blk_ns null;
            } else null;
            if (post_ffn_i8) {
                const pf_sc_off: usize = (@as(usize, cur_rows) * H + 255) & ~@as(usize, 255);
                enc.setPipeline(ep.residual_norm_fast_i8);
                enc.setBuffer(self.delta_buf, 0, 0);
                enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                enc.setRef(if (el.is_moe) el.shared_output_norm else el.post_ffn_norm, 2);
                enc.setRef(el.post_ffn_norm, 3);
                enc.setRef(el.post_ffn_res_coefs, 4);
                enc.setRef(next_w_ref, 5);
                enc.setBuffer(self.ergo_res_buf, 0, 6);
                enc.setBuffer(self.normed_buf, 0, 7);
                enc.setValue(ErgoResidualNormParams{
                    .rows = cur_rows,
                    .hidden = H,
                    .has_shared = if (el.is_moe) 1 else 0,
                    .has_next_norm = if (self.w.layers[li + 1].ergo.wqkv.q8.rht512) @as(u32, 6) else if (self.w.layers[li + 1].ergo.wqkv.q8.per_row) @as(u32, 4) else @as(u32, 2),
                    .eps = c.rms_eps,
                }, 8);
                enc.setBuffer(self.ergo_moe_xrot_buf, 0, 9);
                enc.setBuffer(self.ergo_moe_xrot_buf, pf_sc_off, 10);
                enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                prequant_norm_i8 = true;
            } else if (H == 8192) {
                const v7_bf16x_b2 = (fitqEnvU32("ERGO_FITQ_V7_BF16X", 1) != 0);
                const f16x_b2 = fitqUseF16X(cur_rows);
                if (fuse_wsum_f32_into_res and fitq_use_sq_part) {
                    const ff = self.p.fitq.?.fast.?;
                    const dummy = self.w.fitq_store.?.dummyRef();
                    const want_rht = (post_ffn_fitq_sign != null);
                    if (v10_par_b != 0 and fitq_have_sq_sh and f16x_b2 and want_rht) {
                        // 1. 64-TG parallel expert wsum + shared add -> delta_buf + sq_b_part (@40960)
                        const b2_p = FitqResNormRhtParams{
                            .rows = cur_rows,
                            .hidden = H,
                            .has_shared = @intCast(c.num_experts_per_tok),
                            .has_next_norm = if (has_next) 1 else 0,
                            .eps = c.rms_eps,
                            .out_mode = 4,
                            .has_sign = 1,
                        };
                        enc.setPipeline(if (fitqEnvU32("ERGO_FITQ_V11_B2_U4", 0) != 0) ff.b2_combine_sq_u4 else ff.b2_combine_sq);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                        enc.setRef(el.shared_output_norm, 2);
                        enc.setBuffer(self.fitq_sq_part_buf, 0, 3);
                        enc.setBuffer(self.fitq_sq_part_buf, 32768, 4);
                        enc.setBuffer(self.moe_inds_buf, 0, 5);
                        enc.setBuffer(self.moe_weights_buf, 0, 6);
                        enc.setRef(el.expert_output_norm, 7);
                        enc.setBuffer(self.delta_buf, 0, 8);
                        enc.setBuffer(self.fitq_sq_part_buf, 40960, 9);
                        enc.setValue(b2_p, 10);
                        enc.dispatchGroups(.{ .width = 64, .height = cur_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        const can_b2_inv_r: bool = (v10_par_b == 1) and (li + 1 < c.num_layers) and
                            (li + 2 < c.num_layers or cur_rows == 1 or all_row_logits or self.ergo_ms_batch_active or self.ergo_ms_prefill_stream != null) and
                            (self.w.layers[li + 1].ergo.wqkv == .fitq) and
                            (self.w.layers[li + 1].ergo.is_local or !self.ergo_kv_q8) and
                            (fitqEnvU32("ERGO_FITQ_V9_FUSE_WQKV", 1) != 0);
                        if (can_b2_inv_r) {
                            // 2a. 8-TG 1-pass parallel residual update + RHT_in (skips normed_buf write, defers inv_r!)
                            var b2_r = b2_p;
                            b2_r.has_next_norm = 0;
                            enc.setPipeline(ff.res_norm_rht_8tg_f16);
                            enc.setBuffer(self.delta_buf, 0, 0);
                            enc.setBuffer(self.fitq_sq_part_buf, 40960, 1);
                            enc.setRef(el.post_ffn_norm, 2);
                            enc.setRef(el.post_ffn_res_coefs, 3);
                            enc.setRef(next_w_ref, 4);
                            enc.setBuffer(self.ergo_res_buf, 0, 5);
                            enc.setBuffer(self.normed_buf, 0, 6);
                            enc.setRef(post_ffn_fitq_sign.?, 7);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 8);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 9);
                            enc.setBuffer(self.fitq_sq_part_buf, 49152, 10);
                            enc.setValue(b2_r, 11);
                            enc.dispatchGroups(.{ .width = 8, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            fitq_pre_rotated = true;
                            fitq_pending_inv_r = true;
                        } else {
                            // 2b. 8-TG 2-pass bit-exact residual update + norm + RHT_in (Mode 2 or L63->lm_head!)
                            enc.setPipeline(ff.res_update_8tg);
                            enc.setBuffer(self.delta_buf, 0, 0);
                            enc.setBuffer(self.fitq_sq_part_buf, 40960, 1);
                            enc.setRef(el.post_ffn_norm, 2);
                            enc.setRef(el.post_ffn_res_coefs, 3);
                            enc.setBuffer(self.ergo_res_buf, 0, 4);
                            enc.setBuffer(self.fitq_sq_part_buf, 49152, 5);
                            enc.setValue(b2_p, 6);
                            enc.dispatchGroups(.{ .width = 8, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            enc.barrier();

                            enc.setPipeline(ff.norm_rht_8tg_f16);
                            enc.setBuffer(self.ergo_res_buf, 0, 0);
                            enc.setBuffer(self.fitq_sq_part_buf, 49152, 1);
                            enc.setRef(next_w_ref, 2);
                            enc.setBuffer(self.normed_buf, 0, 3);
                            enc.setRef(post_ffn_fitq_sign.?, 4);
                            enc.setBuffer(self.fitq_x_bf16_buf, 0, 5);
                            enc.setBuffer(self.fitq_blk_sums_buf, 0, 6);
                            enc.setValue(b2_p, 7);
                            enc.dispatchGroups(.{ .width = 8, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                            fitq_pre_rotated = true;
                            fitq_pending_inv_r = false;
                        }
                    } else {
                        const out_mode: u32 = if (!want_rht) 3 else if (f16x_b2) 4 else if (cur_rows == 1 and !v7_bf16x_b2) 0 else 1;
                        enc.setPipeline(ff.res_norm_wsum_f32_sq_rht);
                        enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                        enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                        enc.setRef(el.shared_output_norm, 2);
                        enc.setRef(el.post_ffn_norm, 3);
                        enc.setRef(el.post_ffn_res_coefs, 4);
                        enc.setRef(next_w_ref, 5);
                        enc.setBuffer(self.ergo_res_buf, 0, 6);
                        enc.setBuffer(self.normed_buf, 0, 7);
                        enc.setValue(FitqResNormRhtParams{
                            .rows = cur_rows,
                            .hidden = H,
                            .has_shared = @intCast(c.num_experts_per_tok),
                            .has_next_norm = if (has_next) 1 else 0,
                            .eps = c.rms_eps,
                            .out_mode = out_mode,
                            .has_sign = if (want_rht) 1 else 0,
                        }, 8);
                        enc.setBuffer(self.fitq_sq_part_buf, 0, 9);
                        enc.setBuffer(self.moe_inds_buf, 0, 10);
                        enc.setBuffer(self.moe_weights_buf, 0, 11);
                        enc.setRef(el.expert_output_norm, 12);
                        enc.setRef(post_ffn_fitq_sign orelse dummy, 13);
                        enc.setBuffer(self.fitq_x_f32_buf, 0, 14);
                        enc.setBuffer(self.fitq_x_bf16_buf, 0, 15);
                        enc.setBuffer(self.fitq_blk_sums_buf, 0, 16);
                        enc.setBuffer(self.fitq_x_blk_sums_bf16_buf, 0, 17);
                        enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                        fitq_pre_rotated = want_rht;
                    }
                } else if (fuse_wsum_f32_into_res) {
                    enc.setPipeline(ep.residual_norm_wsum_f32_fast);
                    enc.setBuffer(self.ergo_expert_f32_buf, 0, 0);
                    enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                    enc.setRef(el.shared_output_norm, 2);
                    enc.setRef(el.post_ffn_norm, 3);
                    enc.setRef(el.post_ffn_res_coefs, 4);
                    enc.setRef(next_w_ref, 5);
                    enc.setBuffer(self.ergo_res_buf, 0, 6);
                    enc.setBuffer(self.normed_buf, 0, 7);
                    enc.setValue(ErgoResidualNormParams{
                        .rows = cur_rows,
                        .hidden = H,
                        .has_shared = @intCast(c.num_experts_per_tok),
                        .has_next_norm = if (has_next) 1 else 0,
                        .eps = c.rms_eps,
                    }, 8);
                    enc.setBuffer(self.ergo_inv_rms_buf, 0, 9);
                    enc.setBuffer(self.moe_inds_buf, 0, 10);
                    enc.setBuffer(self.moe_weights_buf, 0, 11);
                    enc.setRef(el.expert_output_norm, 12);
                    enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                } else if (fuse_wsum_into_res) {
                    enc.setPipeline(ep.residual_norm_wsum_fast);
                    enc.setBuffer(self.ergo_moe_xrot_buf, 0, 0);
                    enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                    enc.setRef(el.shared_output_norm, 2);
                    enc.setRef(el.post_ffn_norm, 3);
                    enc.setRef(el.post_ffn_res_coefs, 4);
                    enc.setRef(next_w_ref, 5);
                    enc.setBuffer(self.ergo_res_buf, 0, 6);
                    enc.setBuffer(self.normed_buf, 0, 7);
                    enc.setValue(ErgoResidualNormParams{
                        .rows = cur_rows,
                        .hidden = H,
                        .has_shared = @intCast(c.num_experts_per_tok),
                        .has_next_norm = if (has_next) 1 else 0,
                        .eps = c.rms_eps,
                    }, 8);
                    enc.setBuffer(self.moe_weights_buf, 0, 9);
                    enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                } else if (post_ffn_fitq_sign) |fsign| {
                    const ff = self.p.fitq.?.fast.?;
                    enc.setPipeline(ff.res_norm_rht);
                    enc.setBuffer(self.delta_buf, 0, 0);
                    enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                    enc.setRef(if (el.is_moe) el.shared_output_norm else el.post_ffn_norm, 2);
                    enc.setRef(el.post_ffn_norm, 3);
                    enc.setRef(el.post_ffn_res_coefs, 4);
                    enc.setRef(next_w_ref, 5);
                    enc.setBuffer(self.ergo_res_buf, 0, 6);
                    enc.setBuffer(self.normed_buf, 0, 7);
                    enc.setValue(FitqResNormRhtParams{
                        .rows = cur_rows,
                        .hidden = H,
                        .has_shared = if (el.is_moe) 1 else 0,
                        .has_next_norm = if (has_next) 1 else 0,
                        .eps = c.rms_eps,
                        .out_mode = if (f16x_b2) 4 else if (cur_rows == 1 and !v7_bf16x_b2) 0 else 1,
                        .has_sign = 1,
                    }, 8);
                    enc.setRef(fsign, 9);
                    enc.setBuffer(self.fitq_x_f32_buf, 0, 10);
                    enc.setBuffer(self.fitq_x_bf16_buf, 0, 11);
                    enc.setBuffer(self.fitq_blk_sums_buf, 0, 12);
                    enc.setBuffer(self.fitq_x_blk_sums_bf16_buf, 0, 13);
                    enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                    fitq_pre_rotated = true;
                } else {
                    enc.setPipeline(ep.residual_norm_fast);
                    enc.setBuffer(self.delta_buf, 0, 0);
                    enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                    enc.setRef(if (el.is_moe) el.shared_output_norm else el.post_ffn_norm, 2);
                    enc.setRef(el.post_ffn_norm, 3);
                    enc.setRef(el.post_ffn_res_coefs, 4);
                    enc.setRef(next_w_ref, 5);
                    enc.setBuffer(self.ergo_res_buf, 0, 6);
                    enc.setBuffer(self.normed_buf, 0, 7);
                    enc.setValue(ErgoResidualNormParams{
                        .rows = cur_rows,
                        .hidden = H,
                        .has_shared = if (el.is_moe) 1 else 0,
                        .has_next_norm = if (has_next) 1 else 0,
                        .eps = c.rms_eps,
                    }, 8);
                    enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
                }
                prequant_norm_i8 = false;
            } else {
                enc.setPipeline(ep.residual_norm);
                enc.setBuffer(self.delta_buf, 0, 0);
                enc.setBuffer(self.moe_shared_out_buf, 0, 1);
                enc.setRef(if (el.is_moe) el.shared_output_norm else el.post_ffn_norm, 2);
                enc.setRef(el.post_ffn_norm, 3);
                enc.setRef(el.post_ffn_residual_scale, 4);
                enc.setRef(next_w_ref, 5);
                enc.setBuffer(self.ergo_res_buf, 0, 6);
                enc.setBuffer(self.normed_buf, 0, 7);
                enc.setValue(ErgoResidualNormParams{
                    .rows = cur_rows,
                    .hidden = H,
                    .has_shared = if (el.is_moe) 1 else 0,
                    .has_next_norm = if (has_next) 1 else 0,
                    .eps = c.rms_eps,
                }, 8);
                enc.dispatchGroups(.{ .width = 1, .height = cur_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            enc.barrier();

            if (self.ergo_tap_after) {
                if (self.taps_buf) |tbuf| {
                    if (tap_cursor < ergo_mod.dspark_target_layers.len and li == ergo_mod.dspark_target_layers[tap_cursor]) {
                        const cnt: u32 = cur_rows * H;
                        enc.setPipeline(ep.f32_to_bf16);
                        enc.setBuffer(self.ergo_res_buf, 0, 0);
                        enc.setBuffer(tbuf, tap_cursor * self.taps_layer_stride, 1);
                        enc.setValue(cnt, 2);
                        enc.dispatchThreads(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                        tap_cursor += 1;
                    }
                }
            }

            if (self.diag_capture) {
                enc.end();
                cb.commit();
                try self.ctx.waitIdle();
                self.recordErgoDiag(cur_rows, el.is_moe);
                cb = self.ctx.beginCommandBuffer();
                enc = cb.beginCompute();
            } else if ((li + 1) % commit_every == 0 and li + 1 < c.num_layers) {
                enc.updateFence(self.fence);
                enc.end();
                cb.commit();
                cb = self.ctx.beginCommandBuffer();
                enc = cb.beginCompute();
                enc.waitFence(self.fence);
            }
        }

        // 3. LM Head (`output.weight`) + Argmax
        if (want_logits) {
            const logit_rows: u32 = if (all_row_logits) rows else 1;
            const h_in_off: usize = if (all_row_logits) 0 else @as(usize, cur_rows - 1) * c.hidden_size * 2;
            if (fitq_pre_rotated and self.w.lm_head == .fitq and (all_row_logits or cur_rows == 1)) {
                self.dispatchFitqLinearEx(&enc, self.normed_buf.view(h_in_off), self.w.lm_head.fitq, self.logits_buf.view(0), logit_rows, false, false, true);
            } else {
                self.dispatchQk(&enc, self.normed_buf.view(h_in_off), self.w.lm_head, self.sums_buf.view(0), self.logits_buf.view(0), logit_rows, 1);
            }
            enc.barrier();

            const chunks: u32 = @intCast((c.vocab_size + 1023) / 1024);
            const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = chunks, .rows = logit_rows };
            enc.setPipeline(self.p.argmax_stage1);
            enc.setBuffer(self.logits_buf, 0, 0);
            enc.setBuffer(self.argmax_val_buf, 0, 1);
            enc.setBuffer(self.argmax_idx_buf, 0, 2);
            enc.setValue(ap, 3);
            enc.dispatchGroups(.{ .width = chunks, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p.argmax_stage2);
            enc.setBuffer(self.argmax_val_buf, 0, 0);
            enc.setBuffer(self.argmax_idx_buf, 0, 1);
            enc.setBuffer(self.out_tok_buf, 0, 2);
            enc.setBuffer(self.out_val_buf, 0, 3);
            enc.setValue(ap, 4);
            enc.dispatchGroups(.{ .width = 1, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        enc.end();
        cb.commit();
        const encode_ms = nowMs() - t_start;

        try self.ctx.waitIdle();
        const wall_ms = nowMs() - t_start;
        self.last_timing = .{ .wall_ms = wall_ms, .encode_ms = encode_ms };
    }

    fn executeNemotronH(
        self: *Model,
        rows: u32,
        want_logits: bool,
        commit_immediately: bool,
        all_row_logits: bool,
        need_full_logits: bool,
        is_tree: bool,
        t_start: f64,
    ) !void {
        const c = self.c;
        const commit_every: usize = if (self.ctx.isMetal4() and c.num_layers >= 48) 8 else c.num_layers;
        const mamba_inter: u32 = @intCast(c.mambaInterDim());
        const mamba_conv: u32 = @intCast(c.mambaConvDim());
        const mamba_in_stride: u32 = @intCast(c.mambaInProjOut());
        const attn_qkv_stride: u32 = @intCast(c.qProjOut() + 2 * c.kvProjOut());

        const use_qmv_fused_1 = (rows == 1 and use_qmv_1 and use_fused_1);
        const norm_sums_stride: u32 = if (rows == 1 and use_qmv_1) 0 else self.sums_stride;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // 1. Token embeddings -> h_buf + Layer 0 RMSNorm -> normed_buf (+ sums)
        self.dispatchEmbed(&enc, self.tokens_buf.view(0), self.h_buf.view(0), rows);
        enc.barrier();

        enc.setPipeline(self.p.rms_norm_sums);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setRef(self.w.layers[0].input_norm, 1);
        enc.setBuffer(self.normed_buf, 0, 2);
        enc.setBuffer(self.sums_buf, 0, 3);
        enc.setValue(NormParams{
            .rows = rows,
            .hidden = @intCast(c.hidden_size),
            .sums_stride = norm_sums_stride,
            .eps = c.rms_eps,
        }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // 2. 52 single-mixer layers (Mamba-2 / Sparse MoE / NoPE GQA Attention)
        var mamba_idx: usize = 0;
        var full_idx: usize = 0;
        for (0..c.num_layers) |li| {
            const lw = self.w.layers[li];
            switch (lw.kind) {
                .mamba => {
                    const st_ref = self.mamba_state_buf.view(mamba_idx * self.mamba_state_stride);
                    const h_in_ref = self.mamba_hist_buf.view(mamba_idx * self.mamba_hist_stride);
                    const h_out_ref = self.mamba_hist_alt_buf.view(mamba_idx * self.mamba_hist_stride);
                    mamba_idx += 1;

                    self.dispatchQk(&enc, self.normed_buf.view(0), lw.mamba.in_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.mamba2_conv_silu.?);
                    enc.setBuffer(self.proj_big_buf, 0, 0);
                    enc.setRef(lw.mamba.conv_weight, 1);
                    enc.setRef(lw.mamba.conv_bias, 2);
                    enc.setRef(h_in_ref, 3);
                    enc.setBuffer(self.mamba_conv_out_buf, 0, 4);
                    enc.setRef(h_out_ref, 5);
                    enc.setValue(MambaConvParams{
                        .rows = rows,
                        .inter_dim = mamba_inter,
                        .conv_dim = mamba_conv,
                        .in_proj_stride = mamba_in_stride,
                        .commit_hist = if (commit_immediately) 1 else 0,
                    }, 6);
                    enc.dispatchThreads(.{ .width = mamba_conv, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(self.p.mamba2_ssm_scan.?);
                    enc.setBuffer(self.mamba_conv_out_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setRef(lw.mamba.a_log, 2);
                    enc.setRef(lw.mamba.dt_bias, 3);
                    enc.setRef(lw.mamba.d_skip, 4);
                    enc.setRef(st_ref, 5);
                    enc.setBuffer(self.mamba_ssm_out_buf, 0, 6);
                    enc.setValue(MambaSsmParams{
                        .rows = rows,
                        .num_heads = @intCast(c.mamba_num_heads),
                        .head_dim = @intCast(c.mamba_head_dim),
                        .n_groups = @intCast(c.mamba_n_groups),
                        .d_state = @intCast(c.ssm_state_size),
                        .conv_dim = mamba_conv,
                        .in_proj_stride = mamba_in_stride,
                        .dt_offset = mamba_inter + mamba_conv,
                        .commit_state = if (commit_immediately) 1 else 0,
                        .dt_min = c.dt_min,
                        .dt_max = c.dt_max,
                    }, 7);
                    enc.dispatchGroups(.{ .width = c.mamba_num_heads, .height = c.mamba_head_dim / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(self.p.mamba2_norm_gate_sums.?);
                    enc.setBuffer(self.mamba_ssm_out_buf, 0, 0);
                    enc.setBuffer(self.proj_big_buf, 0, 1);
                    enc.setRef(lw.mamba.mamba_norm, 2);
                    enc.setBuffer(self.act_buf, 0, 3);
                    enc.setBuffer(self.sums_buf, 0, 4);
                    enc.setValue(MambaNormParams{
                        .rows = rows,
                        .inter_dim = mamba_inter,
                        .n_groups = @intCast(c.mamba_n_groups),
                        .group_size = @intCast(c.mambaInterDim() / c.mamba_n_groups),
                        .in_proj_stride = mamba_in_stride,
                        .sums_stride = norm_sums_stride,
                        .eps = c.rms_eps,
                    }, 5);
                    enc.dispatchGroups(.{ .width = c.mamba_n_groups, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();

                    self.dispatchQk(&enc, self.act_buf.view(0), lw.mamba.out_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                    enc.barrier();
                },
                .moe => {
                    // Shared expert: up_proj -> ReLU^2 -> down_proj -> delta_buf
                    if (use_qmv_fused_1 and lw.moe.shared_up.isQk4()) {
                        const su_qk = lw.moe.shared_up.qk4;
                        enc.setPipeline(self.p.qmv_1_relu2.?);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(su_qk.ref, 1);
                        enc.setBuffer(self.act_buf, 0, 2);
                        enc.setValue(SharedRelu2Params{
                            .K = @intCast(su_qk.k),
                            .N = @intCast(su_qk.n),
                            .G = @intCast(su_qk.groups()),
                        }, 3);
                        enc.dispatchGroups(.{ .width = su_qk.tiles(), .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        self.dispatchQk(&enc, self.normed_buf.view(0), lw.moe.shared_up, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                        enc.barrier();

                        enc.setPipeline(self.p.relu2_sums.?);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setBuffer(self.act_buf, 0, 1);
                        enc.setBuffer(self.sums_buf, 0, 2);
                        enc.setValue(Relu2Params{
                            .rows = rows,
                            .width = @intCast(c.moe_shared_intermediate_size),
                            .sums_stride = norm_sums_stride,
                        }, 3);
                        enc.dispatchGroups(.{ .width = c.moe_shared_intermediate_size / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    self.dispatchQk(&enc, self.act_buf.view(0), lw.moe.shared_down, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                    enc.barrier();

                    // Router logits -> Sigmoid + e_score_correction_bias top-K selection
                    enc.setPipeline(self.p.moe_gate_logits.?);
                    enc.setBuffer(self.normed_buf, 0, 0);
                    enc.setRef(lw.moe.gate_weight, 1);
                    enc.setBuffer(self.moe_logits_buf, 0, 2);
                    enc.setValue(GateParams{
                        .rows = rows,
                        .hidden = @intCast(c.hidden_size),
                        .n_experts = @intCast(c.n_routed_experts),
                    }, 3);
                    enc.dispatchGroups(.{ .width = (c.n_routed_experts + 3) / 4, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();

                    enc.setPipeline(self.p.moe_topk_select.?);
                    enc.setBuffer(self.moe_logits_buf, 0, 0);
                    enc.setRef(lw.moe.gate_bias, 1);
                    enc.setBuffer(self.moe_inds_buf, 0, 2);
                    enc.setBuffer(self.moe_weights_buf, 0, 3);
                    enc.setValue(TopkParams{
                        .rows = rows,
                        .n_experts = @intCast(c.n_routed_experts),
                        .top_k = @intCast(c.num_experts_per_tok),
                        .norm_topk_prob = if (c.norm_topk_prob) 1 else 0,
                        .routed_scaling_factor = c.routed_scaling_factor,
                    }, 4);
                    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();

                    // Top-K routed experts: M5 tensor-unit batched GEMM (or SIMD batched fallback) on prefill, QMV on decode!
                    if (rows >= 4) {
                        enc.setPipeline(self.p.moe_bucket_tokens.?);
                        enc.setBuffer(self.moe_inds_buf, 0, 0);
                        enc.setBuffer(self.moe_offsets_buf, 0, 1);
                        enc.setBuffer(self.moe_counts_buf, 0, 2);
                        enc.setBuffer(self.moe_buckets_buf, 0, 3);
                        enc.setValue(MoeBucketParams{
                            .rows = rows,
                            .top_k = @intCast(c.num_experts_per_tok),
                            .n_experts = @intCast(c.n_routed_experts),
                        }, 4);
                        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();

                        if (self.p.moe_expert_qk16_batched) |qk16_pso| {
                            const total_slots: u32 = rows * @as(u32, @intCast(c.num_experts_per_tok));
                            const moe_sums_stride: u32 = ((total_slots + 15) / 16) * 16;

                            // Gather bucketed X + group-64 sums for fc1
                            enc.setPipeline(self.p.moe_gather_x_sums.?);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setBuffer(self.moe_buckets_buf, 0, 1);
                            enc.setBuffer(self.moe_x_buf, 0, 2);
                            enc.setBuffer(self.moe_sums_buf, 0, 3);
                            enc.setValue(MoeGatherSumsParams{
                                .total_slots = total_slots,
                                .top_k = @intCast(c.num_experts_per_tok),
                                .K = @intCast(c.hidden_size),
                                .sums_stride = moe_sums_stride,
                                .identity = 0,
                            }, 4);
                            enc.dispatchGroups(.{ .width = c.hidden_size / 64, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            enc.barrier();

                            // M5 hardware tensor-unit fc1 + ReLU^2 -> moe_act_buf (contiguous bucketed order!)
                            enc.setPipeline(qk16_pso);
                            enc.setBuffer(self.moe_x_buf, 0, 0);
                            enc.setRef(lw.moe.fc1_experts, 1);
                            enc.setBuffer(self.moe_sums_buf, 0, 2);
                            enc.setBuffer(self.moe_offsets_buf, 0, 3);
                            enc.setBuffer(self.moe_counts_buf, 0, 4);
                            enc.setBuffer(self.moe_buckets_buf, 0, 5);
                            enc.setBuffer(self.moe_act_buf, 0, 6);
                            enc.setValue(MoeQkParams{
                                .total_slots = total_slots,
                                .n_experts = @intCast(c.n_routed_experts),
                                .K = @intCast(c.hidden_size),
                                .N = @intCast(c.moe_intermediate_size),
                                .G = @intCast(c.hidden_size / 64),
                                .sums_stride = @intCast(moe_sums_stride),
                                .apply_relu2 = 1,
                                .scatter_out = 0,
                                .expert_stride = @intCast(lw.moe.fc1_expert_stride),
                            }, 7);
                            enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();

                            // In-place group-64 sums over moe_act_buf for fc2
                            enc.setPipeline(self.p.moe_gather_x_sums.?);
                            enc.setBuffer(self.moe_act_buf, 0, 0);
                            enc.setBuffer(self.moe_buckets_buf, 0, 1);
                            enc.setBuffer(self.moe_act_buf, 0, 2);
                            enc.setBuffer(self.moe_sums_buf, 0, 3);
                            enc.setValue(MoeGatherSumsParams{
                                .total_slots = total_slots,
                                .top_k = @intCast(c.num_experts_per_tok),
                                .K = @intCast(c.moe_intermediate_size),
                                .sums_stride = moe_sums_stride,
                                .identity = 1,
                            }, 4);
                            enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 64, .height = total_slots, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                            enc.barrier();

                            // M5 hardware tensor-unit fc2 -> scatter directly to moe_out_buf[slot]!
                            enc.setPipeline(qk16_pso);
                            enc.setBuffer(self.moe_act_buf, 0, 0);
                            enc.setRef(lw.moe.fc2_experts, 1);
                            enc.setBuffer(self.moe_sums_buf, 0, 2);
                            enc.setBuffer(self.moe_offsets_buf, 0, 3);
                            enc.setBuffer(self.moe_counts_buf, 0, 4);
                            enc.setBuffer(self.moe_buckets_buf, 0, 5);
                            enc.setBuffer(self.moe_out_buf, 0, 6);
                            enc.setValue(MoeQkParams{
                                .total_slots = total_slots,
                                .n_experts = @intCast(c.n_routed_experts),
                                .K = @intCast(c.moe_intermediate_size),
                                .N = @intCast(c.hidden_size),
                                .G = @intCast(c.moe_intermediate_size / 64),
                                .sums_stride = @intCast(moe_sums_stride),
                                .apply_relu2 = 0,
                                .scatter_out = 1,
                                .expert_stride = @intCast(lw.moe.fc2_expert_stride),
                            }, 7);
                            enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                        } else {
                            enc.setPipeline(self.p.moe_expert_qmm_batched.?);
                            enc.setBuffer(self.normed_buf, 0, 0);
                            enc.setRef(lw.moe.fc1_experts, 1);
                            enc.setBuffer(self.moe_offsets_buf, 0, 2);
                            enc.setBuffer(self.moe_counts_buf, 0, 3);
                            enc.setBuffer(self.moe_buckets_buf, 0, 4);
                            enc.setBuffer(self.moe_act_buf, 0, 5);
                            enc.setValue(MoeBatchedParams{
                                .top_k = @intCast(c.num_experts_per_tok),
                                .n_experts = @intCast(c.n_routed_experts),
                                .K = @intCast(c.hidden_size),
                                .N = @intCast(c.moe_intermediate_size),
                                .G = @intCast(c.hidden_size / 64),
                                .apply_relu2 = 1,
                                .x_per_expert = 0,
                                .expert_stride = @intCast(lw.moe.fc1_expert_stride),
                            }, 6);
                            enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();

                            enc.setPipeline(self.p.moe_expert_qmm_batched.?);
                            enc.setBuffer(self.moe_act_buf, 0, 0);
                            enc.setRef(lw.moe.fc2_experts, 1);
                            enc.setBuffer(self.moe_offsets_buf, 0, 2);
                            enc.setBuffer(self.moe_counts_buf, 0, 3);
                            enc.setBuffer(self.moe_buckets_buf, 0, 4);
                            enc.setBuffer(self.moe_out_buf, 0, 5);
                            enc.setValue(MoeBatchedParams{
                                .top_k = @intCast(c.num_experts_per_tok),
                                .n_experts = @intCast(c.n_routed_experts),
                                .K = @intCast(c.moe_intermediate_size),
                                .N = @intCast(c.hidden_size),
                                .G = @intCast(c.moe_intermediate_size / 64),
                                .apply_relu2 = 0,
                                .x_per_expert = 1,
                                .expert_stride = @intCast(lw.moe.fc2_expert_stride),
                            }, 6);
                            enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = c.n_routed_experts, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                    } else {
                        enc.setPipeline(self.p.moe_expert_qmv.?);
                        enc.setBuffer(self.normed_buf, 0, 0);
                        enc.setRef(lw.moe.fc1_experts, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_act_buf, 0, 3);
                        enc.setValue(MoeExpertParams{
                            .rows = rows,
                            .top_k = @intCast(c.num_experts_per_tok),
                            .K = @intCast(c.hidden_size),
                            .N = @intCast(c.moe_intermediate_size),
                            .G = @intCast(c.hidden_size / 64),
                            .apply_relu2 = 1,
                            .x_per_expert = 0,
                            .expert_stride = @intCast(lw.moe.fc1_expert_stride),
                        }, 4);
                        enc.dispatchGroups(.{ .width = c.moe_intermediate_size / 32, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        enc.setPipeline(self.p.moe_expert_qmv.?);
                        enc.setBuffer(self.moe_act_buf, 0, 0);
                        enc.setRef(lw.moe.fc2_experts, 1);
                        enc.setBuffer(self.moe_inds_buf, 0, 2);
                        enc.setBuffer(self.moe_out_buf, 0, 3);
                        enc.setValue(MoeExpertParams{
                            .rows = rows,
                            .top_k = @intCast(c.num_experts_per_tok),
                            .K = @intCast(c.moe_intermediate_size),
                            .N = @intCast(c.hidden_size),
                            .G = @intCast(c.moe_intermediate_size / 64),
                            .apply_relu2 = 0,
                            .x_per_expert = 1,
                            .expert_stride = @intCast(lw.moe.fc2_expert_stride),
                        }, 4);
                        enc.dispatchGroups(.{ .width = c.hidden_size / 32, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    enc.setPipeline(self.p.moe_combine_shared.?);
                    enc.setBuffer(self.moe_out_buf, 0, 0);
                    enc.setBuffer(self.moe_weights_buf, 0, 1);
                    enc.setBuffer(self.delta_buf, 0, 2);
                    enc.setValue(MoeCombineParams{
                        .rows = rows,
                        .hidden = @intCast(c.hidden_size),
                        .top_k = @intCast(c.num_experts_per_tok),
                    }, 3);
                    enc.dispatchThreads(.{ .width = c.hidden_size, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                },
                .full => {
                    const k_ref = self.k_cache_buf.view(full_idx * self.kv_layer_stride);
                    const v_ref = self.v_cache_buf.view(full_idx * self.kv_layer_stride);
                    full_idx += 1;

                    self.dispatchQk(&enc, self.normed_buf.view(0), lw.full.qkv_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), rows, 1);
                    enc.barrier();

                    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
                    if (rows == 1 and commit_immediately and use_qmv_fused_1 and !is_tree) {
                        enc.setPipeline(self.p.attn_std128_decode_1);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(self.w.final_norm, 1);
                        enc.setBuffer(self.inv_freq_buf, 0, 2);
                        enc.setRef(k_ref, 3);
                        enc.setRef(v_ref, 4);
                        enc.setBuffer(self.act_buf, 0, 5);
                        enc.setValue(Std128Decode1Params{
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .qkv_stride = attn_qkv_stride,
                            .has_bias = 0,
                            .use_rope = 0, // Nemotron-H uses NoPE!
                            .pos = self.pos,
                            .scale = scale,
                        }, 6);
                        enc.setRef(self.w.final_norm, 7);
                        enc.setRef(self.w.final_norm, 8);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    } else {
                        enc.setPipeline(self.p.attn_std128_rope_store);
                        enc.setBuffer(self.proj_big_buf, 0, 0);
                        enc.setRef(self.w.final_norm, 1);
                        enc.setBuffer(self.inv_freq_buf, 0, 2);
                        enc.setBuffer(self.positions_buf, 0, 3);
                        enc.setBuffer(self.kv_slots_buf, 0, 4);
                        enc.setBuffer(self.attn_q_buf, 0, 5);
                        enc.setRef(k_ref, 6);
                        enc.setRef(v_ref, 7);
                        enc.setValue(Std128PrepParams{
                            .rows = rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .qkv_stride = attn_qkv_stride,
                            .has_bias = 0,
                            .use_rope = 0, // Nemotron-H uses NoPE!
                        }, 8);
                        enc.setRef(self.w.final_norm, 9);
                        enc.setRef(self.w.final_norm, 10);
                        enc.dispatchGroups(.{ .width = c.num_heads + c.num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                        enc.barrier();

                        const fp = AttnFlashParams{
                            .rows = rows,
                            .num_heads = @intCast(c.num_heads),
                            .num_kv_heads = @intCast(c.num_kv_heads),
                            .qkv_stride = attn_qkv_stride,
                            .sums_stride = norm_sums_stride,
                            .scale = scale,
                            .splits = 1,
                            .base_pos = self.pos,
                            .is_tree = if (is_tree) 1 else 0,
                        };
                        enc.setPipeline(self.p.attn_std128_flash);
                        enc.setBuffer(self.attn_q_buf, 0, 0);
                        enc.setRef(k_ref, 1);
                        enc.setRef(v_ref, 2);
                        enc.setBuffer(self.seq_lens_buf, 0, 3);
                        enc.setBuffer(self.tree_masks_buf, 0, 4);
                        enc.setBuffer(self.act_buf, 0, 5);
                        enc.setBuffer(self.sums_buf, 0, 6);
                        enc.setValue(fp, 7);
                        enc.dispatchGroups(.{ .width = c.num_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                    }

                    self.dispatchQk(&enc, self.act_buf.view(0), lw.full.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), rows, 1);
                    enc.barrier();
                },
                .linear, .short_conv => unreachable,
            }

            // Residual add + next layer RMSNorm (or final_norm)
            if (li + 1 < c.num_layers) {
                enc.setPipeline(self.p.add_rms_norm_sums);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(self.delta_buf, 0, 1);
                enc.setRef(self.w.layers[li + 1].input_norm, 2);
                enc.setBuffer(self.normed_buf, 0, 3);
                enc.setBuffer(self.sums_buf, 0, 4);
                enc.setValue(NormParams{
                    .rows = rows,
                    .hidden = @intCast(c.hidden_size),
                    .sums_stride = norm_sums_stride,
                    .eps = c.rms_eps,
                }, 5);
                enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            } else if (want_logits) {
                const norm_rows: u32 = if (all_row_logits) rows else 1;
                const h_off: usize = if (all_row_logits) 0 else @as(usize, rows - 1) * c.hidden_size * 2;
                enc.setPipeline(self.p.add_rms_norm_sums);
                enc.setBuffer(self.h_buf, h_off, 0);
                enc.setBuffer(self.delta_buf, h_off, 1);
                enc.setRef(self.w.final_norm, 2);
                enc.setBuffer(self.normed_buf, 0, 3);
                enc.setBuffer(self.sums_buf, 0, 4);
                enc.setValue(NormParams{
                    .rows = norm_rows,
                    .hidden = @intCast(c.hidden_size),
                    .sums_stride = if (norm_rows == 1 and use_qmv_1) 0 else self.sums_stride,
                    .eps = c.rms_eps,
                }, 5);
                enc.dispatchGroups(.{ .width = norm_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }

            if ((li + 1) % commit_every == 0 and li + 1 < c.num_layers) {
                enc.updateFence(self.fence);
                enc.end();
                cb.commit();
                cb = self.ctx.beginCommandBuffer();
                enc = cb.beginCompute();
                enc.waitFence(self.fence);
            }
        }

        // 3. LM Head + Argmax
        if (want_logits) {
            const logit_rows: u32 = if (all_row_logits) rows else 1;
            if (logit_rows == 1 and use_qmv_fused_1 and !need_full_logits and self.w.lm_head.isQk4()) {
                const lm_qk = self.w.lm_head.qk4;
                const lm_tiles: u32 = @intCast(lm_qk.tiles());
                enc.setPipeline(self.p.qmv_1_argmax);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setRef(lm_qk.ref, 1);
                enc.setBuffer(self.argmax_val_buf, 0, 2);
                enc.setBuffer(self.argmax_idx_buf, 0, 3);
                enc.setValue(QkParams{
                    .M = 1,
                    .K = @intCast(lm_qk.k),
                    .N = @intCast(c.vocab_size),
                    .G = @intCast(lm_qk.groups()),
                    .first_row = 0,
                    .sums_stride = 0,
                    .tile_first = 0,
                }, 4);
                enc.dispatchGroups(.{ .width = lm_tiles, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = lm_tiles, .rows = 1 };
                enc.setPipeline(self.p.argmax_stage2);
                enc.setBuffer(self.argmax_val_buf, 0, 0);
                enc.setBuffer(self.argmax_idx_buf, 0, 1);
                enc.setBuffer(self.out_tok_buf, 0, 2);
                enc.setBuffer(self.out_val_buf, 0, 3);
                enc.setValue(ap, 4);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                self.dispatchQk(&enc, self.normed_buf.view(0), self.w.lm_head, self.sums_buf.view(0), self.logits_buf.view(0), logit_rows, 1);
                enc.barrier();

                const chunks: u32 = @intCast((c.vocab_size + 1023) / 1024);
                const ap = ArgmaxParams{ .vocab = @intCast(c.vocab_size), .chunks = chunks, .rows = logit_rows };
                enc.setPipeline(self.p.argmax_stage1);
                enc.setBuffer(self.logits_buf, 0, 0);
                enc.setBuffer(self.argmax_val_buf, 0, 1);
                enc.setBuffer(self.argmax_idx_buf, 0, 2);
                enc.setValue(ap, 3);
                enc.dispatchGroups(.{ .width = chunks, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.argmax_stage2);
                enc.setBuffer(self.argmax_val_buf, 0, 0);
                enc.setBuffer(self.argmax_idx_buf, 0, 1);
                enc.setBuffer(self.out_tok_buf, 0, 2);
                enc.setBuffer(self.out_val_buf, 0, 3);
                enc.setValue(ap, 4);
                enc.dispatchGroups(.{ .width = 1, .height = logit_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }

        enc.end();
        cb.commit();
        const encode_ms = nowMs() - t_start;

        try self.ctx.waitIdle();
        if (commit_immediately) {
            std.mem.swap(Buffer, &self.mamba_hist_buf, &self.mamba_hist_alt_buf);
        }
        const wall_ms = nowMs() - t_start;
        self.last_timing = .{ .wall_ms = wall_ms, .encode_ms = encode_ms };
    }
};

/// Compile a topological parent array (`parents[0] = -1`, `parents[r] < r`) into a depth-first
/// GDN scan schedule (`steps[i] = row | (restore_slot << 16) | (save_slot << 24)`).
/// Returns the maximum number of concurrent threadgroup state slots needed (1..8).
fn compileTreeSteps(parents: []const i32, steps_out: []u32) u32 {
    const n = parents.len;
    var first_child: [128]i32 = @splat(-1);
    var next_sibling: [128]i32 = @splat(-1);
    var child_count: [128]u32 = @splat(0);

    // Build adjacency lists (reverse iteration preserves ascending child order)
    var i: usize = n;
    while (i > 1) {
        i -= 1;
        const p: usize = @intCast(parents[i]);
        next_sibling[i] = first_child[p];
        first_child[p] = @intCast(i);
        child_count[p] += 1;
    }

    const Frame = struct { node: u32, restore_slot: u32, free_after_restore: bool };
    var stack: [128]Frame = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .node = 0, .restore_slot = 0, .free_after_restore = false };
    sp += 1;

    var slot_used: [8]bool = @splat(false);
    var max_slots: u32 = 0;
    var out_i: usize = 0;

    while (sp > 0) {
        sp -= 1;
        const f = stack[sp];
        if (f.free_after_restore and f.restore_slot > 0) {
            slot_used[f.restore_slot - 1] = false;
        }

        var save_slot: u32 = 0;
        if (child_count[f.node] > 1) {
            // Allocate a free TG slot to save state for non-first children
            for (0..8) |s| {
                if (!slot_used[s]) {
                    slot_used[s] = true;
                    save_slot = @intCast(s + 1);
                    if (save_slot > max_slots) max_slots = save_slot;
                    break;
                }
            }
        }

        steps_out[out_i] = f.node | (f.restore_slot << 16) | (save_slot << 24);
        out_i += 1;

        // Gather children in order, then push onto DFS stack in reverse so child 0 runs immediately
        var kids: [128]u32 = undefined;
        var k_cnt: usize = 0;
        var ch = first_child[f.node];
        while (ch >= 0) {
            kids[k_cnt] = @intCast(ch);
            k_cnt += 1;
            ch = next_sibling[@intCast(ch)];
        }
        var ki: usize = k_cnt;
        while (ki > 0) {
            ki -= 1;
            const is_first = (ki == 0);
            const is_last = (ki + 1 == k_cnt);
            stack[sp] = .{
                .node = kids[ki],
                .restore_slot = if (is_first) 0 else save_slot,
                .free_after_restore = (!is_first and is_last),
            };
            sp += 1;
        }
    }

    return max_slots;
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}
