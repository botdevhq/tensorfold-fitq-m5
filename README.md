# tensorfold-fitq-m5

**Metal 4 INT8 NAX inference engine for open FITQ 1.0 models on Apple Silicon — built by [bot.dev Labs](https://bot.dev) for [Amazon Ergo 1.1T (`botdevhq/Ergo-1.1T-FITQ-3.31bpw`)](https://huggingface.co/botdevhq/Ergo-1.1T-FITQ-3.31bpw) on a single Apple M5 Ultra (512 GB).**

`tensorfold-fitq-m5` extends the bare-metal Zig + Metal `mlx_tf` runtime from [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) with a native **FITQ 1.0** zero-copy loader, handwritten **Metal 4 INT8 NAX (`mpp::tensor_ops`)** decode and prefill kernels, **Ergo DSpark** speculative decoding, **Q8 KV-cache** support for 128K–256K context windows, and live multi-stream OpenAI-compatible HTTP/SSE serving — with zero runtime dependency on Apple MLX.

---

## Acknowledgments

This project builds on generous open work from the community:

- **[@Morrowmake](https://x.com/Morrowmake)** for designing and open-sourcing the **FITQ 1.0** quantization format, trellis codes, and conformance test vectors.
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)** for the upstream bare-metal Zig + Metal `mlx_tf` engine, OpenAI server, and multi-architecture foundation (Apache-2.0; full upstream `LICENSE` and `LICENSES/` notices are preserved verbatim).
- **Amazon** for releasing the open-weights **[Amazon Ergo 1.1T](https://huggingface.co/Amazon-FMR/Ergo-mxfp8)** model and **[Amazon Ergo DSpark](https://huggingface.co/Amazon-FMR/Ergo-dspark)** speculative draft model.

---

## Key Capabilities

- **Native FITQ 1.0 Support (`model.fitq`):** Zero-copy `mmap` loader supporting `t3`, `t3p5`, `t4`, `t5`, `t6` trellis codes, `plain8`, `int8row` embeddings, exact BF16/F32 tensors, and 1024-point Randomized Hadamard Transform (RHT) sign vectors (`activation_route: a8`).
- **Metal 4 INT8 NAX Kernels (`mpp::tensor_ops`):** Handwritten Metal 4 compute kernels targeting Apple M5 matrix accelerators for both single-token decode (split-K coalesced trellis and `plain8` kernels, indirect GPU dispatch, fused RMSNorm + RHT) and long-prompt prefill (bucketed INT8xINT8→INT32 MoE and dense NAX GEMM).
- **Ergo DSpark Speculative Decoding (`--draft`):** Native support for `Amazon-FMR/Ergo-dspark` (3.24B, 5-layer draft network + rank-256 Markov head) with online adaptive verify-depth planning and exact target verification.
- **128K–256K Context with Q8 KV Cache (`ERGO_KV_Q8=1`):** Leverages Ergo's 3:1 local/global hybrid attention (only 16 global layers across 64 total layers, ~33 KiB/token in Q8 KV) to serve 128K–256K contexts alongside a 426 GiB model on a single 512 GB Mac Studio.
- **Live Multi-Stream Serving (`--max-streams`):** Continuous-batching OpenAI-compatible HTTP/SSE server (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/stream-parallel`) with prefix caching, a dedicated non-blocking HTTP accept thread (keeping `/health` and `/v1/models` under 2 ms during long prefills), and an `O(N log N)` heap-based BPE tokenizer for instant 64K+ prompt tokenization.
- **Large-Model Residency Stability (`>=64 GiB`):** Automatically dispatches Metal 4.1 `tensor_ops` INT8 NAX compute shaders over a concurrent `MTLCommandQueue` (`metal3_concurrent`) on Ergo and `>=64 GiB` models, eliminating macOS 26 `MTL4CommandQueue` residency eviction faults above 400 GiB while preserving full M5 NAX throughput. Configurable GPU watchdog timeout via `MLX_TF_GPU_TIMEOUT_MS` (default `90000` ms).
- **Broad Upstream Compatibility:** Retains full upstream `mlx_tf` support for TFQ, MLX affine (`2..8`-bit), BF16/FP16 checkpoints, Qwen2/3/3.5, Llama 3, Gemma 2/3/4, DeepSeek-V2/V3, GLM-4/5, LFM2, Nemotron-H, and VLM vision encoders, plus automatic Metal 3 SIMD fallback (`--force-simd`) on M1–M4 Macs.

---

## Measured Performance (`Ergo 1.1T FITQ 1.0` on Single Apple M5 Ultra 512 GB)

All measurements below were taken on a single **Apple M5 Ultra (80-core GPU, 512 GB unified memory, 1,228 GB/s raw DRAM bandwidth)** running `botdevhq/Ergo-1.1T-FITQ-3.31bpw` (31.2 GB active weights per token).

### 1. Silicon Utilization & Standalone Decode (No Drafter)

| Metric / Kernel | Measured Throughput | Notes |
|---|---:|---|
| `lm_head` projection (unbarriered) | **1,015 GB/s** | 82.7% of raw DRAM spec |
| Zero-math 67 MB copy ceiling (measured) | **918 GB/s** | Empirical per-layer hardware copy limit |
| FITQ MoE `t4` & trunk kernels | **898 GB/s** | 97.8% of measured copy ceiling |
| FITQ 3-bit trellis MoE (`t3`) | **861 GB/s** | 93.7% of measured copy ceiling |
| Standalone plain decode (`Ergo 1.1T FITQ 1.0`) | **25.1 tok/s** | 32/32 bit-exact vs reference |
| *Reference: `Ergo-TFQ-Balanced` (prior baseline)* | *20.5 tok/s* | *Single-stream plain decode* |
| *Reference: Python reference implementation* | *6.1 tok/s* | *Unoptimized baseline* |

### 2. Single-User Decode (With `Amazon-FMR/Ergo-dspark`) & Prefill

| Workload | `Ergo 1.1T FITQ 1.0` + DSpark | Reference Baselines |
|---|---:|---|
| Coding (Rust / Python) | **60.5 tok/s avg · 70.6 tok/s peak** | `Ergo-TFQ-Balanced`: 44.6 avg / 50.1 peak · Ciru `CVQ-v2.3` published single-slot ref: 40.0 tok/s |
| Hard Thinking Math | **51.1 tok/s avg** (41–56 tok/s) | `Ergo-TFQ-Balanced`: 37.2 avg (30–44 tok/s) |
| Prose / Essay | **32.1 tok/s essay · 38.0 tok/s peak** | `Ergo-TFQ-Balanced`: 25.1 essay / 30.1 peak |
| Cold Prefill (16K prompt) | **1,156 tok/s** (`1,422 tok/s` warm 4K chunk) | Prior `v13` default: 706 tok/s · `Ergo-TFQ-Balanced`: 489 tok/s (5.7K) |
| Long Prefill (64K prompt) | **1,138 tok/s** (57.6 s total, 3/3 needles) | Zero-barrier direct-device Q8 global attention |

### 3. Live Multi-Stream Concurrency (Aggregate Decode)

| Concurrency Mode | Aggregate Decode | Per-Stream | Reference Baselines |
|---|---:|---:|---|
| 2 Live Chats (`/v1/chat/completions`) | **35.1 tok/s** | 17.6 tok/s | — |
| 4 Live Chats (`/v1/chat/completions`) | **46.4 tok/s** | 11.6 tok/s | — |
| 8 Live Chats (`/v1/chat/completions`) | **58.6 tok/s** | 7.3 tok/s | Ciru `CVQ-v2.3` published 8-agent sustained ref: 51–52 tok/s |
| 8 Shared-Prefix (`/v1/stream-parallel`) | **64.2 tok/s** | 8.0 tok/s | — |
| 16 Live Chats (`/v1/chat/completions`) | **96.2 tok/s** | 6.0 tok/s | Ciru `CVQ-v2.3` published peak ref: 81.0 tok/s |
| 16-Stream Wave Bench (`wave-bench`) | **81.1 tok/s** | 5.1 tok/s | 128/128 bit-exact |

---

## Requirements

- **Hardware:** Apple Silicon Mac (512 GB unified memory recommended for `Ergo 1.1T FITQ 1.0`; Apple M5 series required for Metal 4 INT8 NAX `mpp::tensor_ops` acceleration).
- **OS & Toolchain:**
  - macOS 26+ with Xcode Command Line Tools (for Metal 4.1 shader compilation)
  - **Zig `0.17.0`** (matching [`.zig-version`](.zig-version))
- **Memory Limit Note (macOS 512 GB):** On 512 GB Apple Silicon systems, raise the GPU wired memory limit before loading a 426 GiB model if macOS defaults cap GPU allocations (456 GiB leaves ~56 GiB headroom for macOS):
  ```bash
  sudo sysctl iogpu.wired_limit_mb=466944
  ```

---

## Build

```bash
git clone https://github.com/botdevhq/tensorfold-fitq-m5.git
cd tensorfold-fitq-m5

# Build the native CLI/server binary (zig-out/bin/mlx_tf) and shared library (zig-out/lib/libmlxtf.dylib)
zig build --release=fast

# Verify binary
./zig-out/bin/mlx_tf --version
```

Optional FITQ 1.0 conformance tests (requires a local checkout of the FITQ 1.0 `FORMAT.md` spec and golden test vectors):

```bash
FITQ_SPEC_DIR=/path/to/fitq-spec zig build test-fitq
```

---

## Serving `botdevhq/Ergo-1.1T-FITQ-3.31bpw`

### 1. Download Weights

```bash
# Install Hugging Face CLI if needed: pip install -U huggingface_hub
hf download botdevhq/Ergo-1.1T-FITQ-3.31bpw --local-dir ./Ergo-1.1T-FITQ-3.31bpw

# Verify integrity of model.fitq
(cd ./Ergo-1.1T-FITQ-3.31bpw && shasum -a 256 -c model.fitq.sha256)

# Optional (recommended for single-user speed): download Amazon Ergo DSpark drafter (6.48 GB)
hf download Amazon-FMR/Ergo-dspark --local-dir ./Ergo-dspark
```

### 2. Launch the OpenAI-Compatible Server

**Recommended Daily Driver — 128K Context (`ERGO_KV_Q8=1`, 4 Concurrent Streams, DSpark Speculative Decoding):**

```bash
ERGO_KV_Q8=1 ./zig-out/bin/mlx_tf serve ./Ergo-1.1T-FITQ-3.31bpw \
  --draft ./Ergo-dspark \
  --max-context 131072 \
  --max-streams 4 \
  --host 127.0.0.1 \
  --port 8080 \
  --name ergo-1.1t-fitq
```

**Extended 256K Context (`ERGO_KV_Q8=1`, 4 Concurrent Streams):**

```bash
ERGO_KV_Q8=1 ./zig-out/bin/mlx_tf serve ./Ergo-1.1T-FITQ-3.31bpw \
  --draft ./Ergo-dspark \
  --max-context 262144 \
  --max-streams 4 \
  --host 127.0.0.1 \
  --port 8080 \
  --name ergo-1.1t-fitq
```

**High-Concurrency Server (8–16 Streams, Standalone Without Drafter):**

```bash
ERGO_KV_Q8=1 ./zig-out/bin/mlx_tf serve ./Ergo-1.1T-FITQ-3.31bpw \
  --max-context 131072 \
  --max-streams 16 \
  --host 127.0.0.1 \
  --port 8080 \
  --name ergo-1.1t-fitq
```

> **Note:** Omitting `--draft` runs standalone plain decode (~25.1 tok/s single-stream) and saves ~6.5 GB of memory. Passing `ERGO_KV_Q8=1` quantizes the global KV cache to 8-bit (~33 KiB/token vs ~64 KiB/token in BF16), enabling comfortable 128K–256K multi-stream operation within 512 GB unified memory.

### 3. Query the Server

```bash
# Health check
curl -s http://127.0.0.1:8080/health

# Streaming chat completion
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ergo-1.1t-fitq",
    "messages": [
      {"role": "user", "content": "Write a concise Rust function that merges overlapping intervals."}
    ],
    "max_tokens": 512,
    "temperature": 0.6,
    "stream": true
  }'
```

### 4. Built-in CLI Diagnostics & Benchmarks

```bash
# Single-prompt CLI generation
ERGO_KV_Q8=1 ./zig-out/bin/mlx_tf generate ./Ergo-1.1T-FITQ-3.31bpw \
  --draft ./Ergo-dspark \
  --prompt "Explain the difference between global and sliding-window attention." \
  --max-tokens 256

# Multi-stream wave benchmark
./zig-out/bin/mlx_tf wave-bench ./Ergo-1.1T-FITQ-3.31bpw --streams 16 --tokens 128

# Standalone kernel roofline benchmark
zig build bench-fitq --release=fast
```

---

## Project Layout

```text
.
├── build.zig               # Zig 0.17.0 build script (mlx_tf CLI/server, libmlxtf.dylib, FITQ tests/benches)
├── include/mlx_tf.h        # C ABI header
├── kernels/                # Embedded Metal 3 & Metal 4 INT8 NAX compute shaders
│   ├── fitq.metal          # Reference FITQ 1.0 decoder & matvec kernels
│   ├── fitq_fast.metal     # Tuned Metal 4 INT8 NAX, fused RHT, coalesced trellis & MoE kernels
│   ├── ergo.metal          # Ergo hybrid attention, router, residual-norm, Q8 KV kernels
│   ├── ergo_nax.metal      # Metal 4 NAX FlashAttention & dense GEMM kernels
│   ├── ergo_dspark.metal   # Ergo DSpark speculative drafter kernels
│   └── ...                 # Upstream TensorFold kernels (attention, GDN, Mamba-2, TFQ, ViT)
├── src/                    # Zig host runtime, FITQ loader, scheduler, OpenAI HTTP/SSE server
├── python/                 # Optional Python SDK wrapper (zero Apple MLX)
├── tests/                  # Production test suite
├── LICENSE                 # Apache-2.0 (upstream TensorFold)
└── LICENSES/               # Third-party license notices
```

---

## License

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and third-party notices in [`LICENSES/`](LICENSES/)). Model weights are governed separately by their respective model licenses (for Amazon Ergo, the Amazon Ergo Open-Weights License).
