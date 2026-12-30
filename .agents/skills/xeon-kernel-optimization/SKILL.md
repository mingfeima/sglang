---
name: xeon-kernel-optimization
description: "Guide for writing and optimizing Intel Xeon (AVX-512 / AMX) CPU kernels in python/sglang/kernels/aot/csrc/cpu/. Covers parallelism mapping, ATen vec and AVX-512 vectorization, compile-time unrolling and dispatch macros, cpu::Workspace scratchpad rules, entry checks, commenting and stride naming conventions, CPU_CAPABILITY_AVX512 and dtype policy, and AMX/cache/fusion optimization techniques. Run with /xeon-kernel-optimization."
---

# Xeon CPU Kernel Optimization Guide

Conventions, reusable primitives, and performance patterns for Intel Xeon (Sapphire Rapids+ AVX-512 / AMX) kernels in `python/sglang/kernels/aot/csrc/cpu/`.

## 1. Key Headers & Infrastructure

Always reuse the existing CPU kernel utilities before writing new helpers:

| File | Provides |
|---|---|
| `common.h` | `CHECK_*` macros, `AT_DISPATCH_BOOL*`, `CPU_DISPATCH_*`, `parallel_for`, `parallel_for_2stage`, `parallel_2d`, `loop_2d`, `get_cache_blocks`, `data_index_init` / `data_index_step`, `Unroll<N>`, `ALWAYS_INLINE`, `div_up`, `get_thread_num`, `conditional_data_ptr` |
| `weight_cache.h` | `cpu::WeightCache` (thread-safe lazy weight packing cache with ABA & version-counter protection) |
| `vec.h` | `CPU_CAPABILITY_AVX512` definition, `load_float_vec2`, `store_float_vec2`, `convert_from_float_ext`, `store_from_float_ext`, `vec_reduce_sum`, `CVT_BF16_TO_FP32`, `CVT_FP8_TO_BF16*`, `CVT_MXFP4_TO_BF16`, `transpose_16x16_32bit`, `transpose_2x32_16bit`, `_mm512_exp_u20_ps`, `_mm512_fexp_u20_ps`, `fast_silu`, `fast_sigmoid`, `fast_gelu`, `fast_sigmoid_glu` |
| `vec_pack.h` | VNNI-2 / VNNI-4 / FP8 / INT4 / MXFP4 packing and unpack helpers |
| `gemm.h` | `TILE_M`/`TILE_N`/`TILE_K`, `block_size_m()` (32), `block_size_n()` (32), `can_use_brgemm<T>(M)`, `CPUQuantMethod`, `CPUActMethod`, `kActQuantParallelThreshold` (65536), `kMxfp4W4A8ActGroupSize` / `kInt4W4A8KBlock` (512) |
| `workspace.h` | `cpu::Workspace` (64B-aligned, 2 MB hugepage-backed, NUMA-safe thread-local scratchpad) and `cpu::reset_workspace()` |
| `torch_extension_cpu.cpp` | PyBind / `TORCH_LIBRARY_IMPL` registration for all `*_cpu` entry points |

---

## 2. Parallelism & Workload Mapping

Choose the parallel pattern that matches your loop structure and batch regime:

### 2.1 Collapsed 1D work — `at::parallel_for` + `data_index_init/step`
- Default for elementwise, norm, activation, RoPE, attention, and linear-attention loops.
- Always pass grain size `0` (`at::parallel_for(0, total, 0, [&](int64_t begin, int64_t end) { ... })`) when work per item is non-trivial, so OpenMP splits across all threads.
- Collapse multi-dimensional iteration spaces (`[B, H, T]` or `[MB, NB]`) with `data_index_init` and `data_index_step` from `common.h` to avoid integer division/modulo inside the hot loop:

```cpp
at::parallel_for(0, B * H * T, 0, [&](int64_t begin, int64_t end) {
  int64_t b{0}, h{0}, t{0};
  data_index_init(begin, b, B, h, H, t, T);
  for (int64_t i = begin; i < end; ++i) {
    // compute for (b, h, t)
    data_index_step(b, B, h, H, t, T);
  }
});
```

### 2.2 2D tiled GEMM / MoE — `parallel_2d` + `loop_2d<T>`
- Always prefer `common.h` parallel wrappers (`parallel_for`, `parallel_2d`) over raw `#pragma omp parallel`.
- Use `parallel_2d(MB, NB, /* m_scale */ ..., /* n_scale */ ..., [&](int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1) { ... })` from `common.h`.
  - Uses the **full** OpenMP team (never resizes the team via `num_threads()`).
  - Models per-M / per-N overhead (`m_scale`, `n_scale`, e.g., runtime B-panel unpacking) and automatically falls back to a flat 1D split (at most 3 contiguous rectangles per thread) when 2D rounding inflates max per-thread tiles by >10% and `n_scale <= m_scale`.
  - **Weighting pitfall (`gemm_int4.cpp`, `#62121`)**: setting `m_scale = 0, n_scale = 1` forces degenerate `1 x NTH` splits whenever `NB` is divisible by `NTH` (e.g., `5120x8704`, `6144x2048` on 40 threads), causing `NTH`-way A-matrix read amplification; conversely `n_scale = 0` over-splits M on large `N` and multiplies weight-unpack cost. Pair non-zero `m_scale` with `n_scale` (e.g., `/* m_scale */ 1, /* n_scale */ 2` for INT4, `1, 4` for FP8).
- Inside `parallel_2d`, iterate `[mb0, mb1) x [nb0, nb1)` with `loop_2d<T>(mb0, mb1, nb0, nb1, chunk_size, [&](int64_t mb, int64_t nb, int64_t nb_offset) { ... })` so `NB` is blocked into L2-resident chunks (`get_cache_blocks<T>`, targeting 50% of 2 MB L2, capped at `MAX_CACHE_BLOCK_SIZE = 32`).

### 2.3 Small-batch / decode regimes
- **Skip OpenMP on tiny tensors via `parallel_for(n, threshold, f)` (`common.h`)**: pass `threshold = div_up(kWorkThreshold, work_per_iter)` (e.g., `kActQuantParallelThreshold = 65536`, `kTopkParallelThreshold = 4096`, `kDequantParallelThreshold = 81920`, dividing by logical work width such as `num_experts` or `out_dim` — not a stride) so `parallel_for` executes single-threaded when `n < threshold` (or `n <= 1`) and uses the **full** OpenMP team without throttling when `n >= threshold`. Use the 2-arg overload `parallel_for(n, f)` for the default `threshold = 2`, and always pass the lambda inline as the last argument (never extract a throwaway `auto fn = ...`).
  - **Pitfall with `at::parallel_for(0, n, grain_size, f)`**: passing `grain_size > 0` to `at::parallel_for` skips OpenMP when `n <= grain_size`, but when `n > grain_size` PyTorch's `ParallelOpenMP.h` still forks all `omp_get_num_threads()` threads and clamps active workers to `min(nth, divup(n, grain_size))`, leaving idle threads at the barrier and regressing medium batches. Prefer `common.h`'s `parallel_for(n, threshold, f)`.
- **Split inner dimensions when outer dims under-saturate cores**:
  - When `num_tokens` is small and `K`/`D` is large (e.g., `mhc_pre_cpu` decode with `S <= 16`, `D = 16K–24K`, or skinny linear `weight_packed_linear` / `linear_bf16_fp32_cpu`), use **Split-K / Split-H** across threads, then reduce partials per token.
  - **Fuse 2-stage Split-K into one OpenMP region via `parallel_for_2stage(n1, n2, threshold2, f1, f2)` (`common.h`, `#63118`)**: runs compute + reduce under a single `#pragma omp parallel` + `#pragma omp barrier` (or `parallel_for` + main-thread reduction when `n2 < threshold2`), eliminating the second OpenMP fork/join. Use `parallel_2d`'s single-task fast path (`total <= 1`) to skip OpenMP entirely for tiny weights (`1x5120`, `12x2048`).
  - When `[num_seqs * Hv]` is smaller than `num_threads` (e.g., `chunk_kda_cpu` / GDN inter-chunk), split along `Dv` (`BV ∈ {32, 64, 128}`) to expose `num_seqs * Hv * NV` parallel tasks.
  - **Split-KV must pair with prepacking** (`flash_attn.cpp`, `#61366`): for under-saturated short-Q / long-KV attention, prepack shared K/V once in parallel (Phase 1) before splitting KV across threads; naive Split-KV without prepacking causes each split worker to repack K/V and can regress (`0.80x`).
- **Decouple regime thresholds from `num_threads`**: use fixed constants (e.g., `kSplitKMaxTokens = 16`, `kAmxMinTokens = 128`) for deterministic numerics and predictable performance across core counts.

### 2.4 Static load balancing for non-uniform workloads (preserving L2 locality)
Avoid OpenMP `schedule(dynamic)` when consecutive tasks share L2-resident data (e.g., KV heads in GQA/attention):
- **Causal zigzag pairing** (`flash_attn.cpp`, `#61366`): map block index `mb` to `mb_idx = (mb & 1) ? (MB - 1 - (mb >> 1)) : (mb >> 1)` so shortest and longest causal Q blocks sit on adjacent indices, balancing static chunks without runtime scheduling overhead.
- **FLOP-weighted prefix-sum partitioning (`parallel_for_cost`)**: for varlen batches where sequence lengths vary widely (e.g., `512`–`4096`), build a single-head prefix cost array (`m_len * max(n_keys, 16)`) and map equal FLOP targets to contiguous task ranges via `std::lower_bound`. Extract this into a standalone helper (`parallel_for_cost`) so the inner kernel stays clean while preserving per-core L2 KV reuse (`1.27x–1.33x` on varlen ViT).
- **MoE expert-grouped LPT snake-fold (`moe_build_expert_ranges` + `loop_2d_experts`, `#62369`)**: for MoE Stage 1 **with runtime weight unpacking** (`INT4_W4A8`, `MXFP4_W4A8_INT8`, `FP8_W8A16`), group contiguous `MB` blocks by expert and dispatch `parallel_2d(num_ranges, NB)` with default `(0, 0)` weights (avoid `n_scale > m_scale` since dim 0 is distinct experts, not shared weights, and keep `use_flat_1d` enabled for prime `NB` like `11`). Keep a zero-overhead decode fast path (`max_len <= 1`), split skewed hot experts (`len > max(8, 2 * avg_blocks)`) or few-expert batches (`num_raw < num_threads`, e.g. EP rank with 1–4 local experts, targeting `div_up(MB, num_threads)`), LPT snake-fold into `P` thread buckets, and alternate heavy-first / light-first across adjacent buckets so compute-bound (large M) and BW-bound (small M) cores overlap (`1.67x–2.49x` under Zipf routing). **Do NOT apply expert grouping to native non-unpacked dtypes (`BF16`, `INT8_W8A8`) or already pre-unpacked Stage 2**: without an unpack penalty, 1-block `parallel_2d(MB, NB)` has finer granularity and avoids `0.44x–0.86x` Zipf regressions from coarsening hot experts into multi-block ranges.

### 2.5 Thread ID gotcha
- `at::get_thread_num()` is lazy-initialized and **only** valid inside `at::parallel_for()`.
- Inside `parallel_2d`, `parallel_for` (from `common.h`), or raw `#pragma omp parallel`, always use `get_thread_num()` (which calls `omp_get_thread_num()`).

---

## 3. Vectorization (`vec.h` & AVX-512 Intrinsics)

Follow a two-tier vectorization model:

### 3.1 Tier 1: ATen `at::vec` + `vec.h` helpers (elementwise, norm, activation, RoPE, reductions)
- Process **two FP32 vectors at a time** (`kVecSize = at::vec::Vectorized<scalar_t>::size()` = 32 BF16/FP16 = 64B cache line) using `load_float_vec2` and `store_float_vec2` / `convert_from_float_ext`, followed by a scalar tail loop:

```cpp
using bVec = at::vec::Vectorized<scalar_t>;
using fVec = at::vec::Vectorized<float>;
constexpr int64_t kVecSize = bVec::size();

int64_t d = 0;
#pragma GCC unroll 4
for (; d <= dim - kVecSize; d += kVecSize) {
  auto [x0, x1] = load_float_vec2(in_ptr + d);
  x0 = fast_silu(x0);
  x1 = fast_silu(x1);
  store_float_vec2(out_ptr + d, x0, x1);
}
for (; d < dim; ++d) {
  float x = static_cast<float>(in_ptr[d]);
  out_ptr[d] = static_cast<scalar_t>(x / (1.f + std::exp(-x)));
}
```

- **Why `convert_from_float_ext` / `store_float_vec2`**: PyTorch's generic `at::vec::convert_from_float` lacks AVX512-BF16 intrinsics; `vec.h` specializes `convert_from_float_ext<at::BFloat16>` to native `_mm512_cvtne2ps_pbh` and `store_from_float_ext<at::BFloat16>` to `_mm512_cvtneps_pbh`.
- Use `vec_reduce_sum` for horizontal reduction; keep 2+ independent accumulators (`vsum0`, `vsum1`) to hide FMA latency.
- Mark hot pointers `__restrict__` so GCC hoists loads and avoids alias checks.

### 3.2 Tier 2: Raw AVX-512 intrinsics (microkernels, VNNI packing, dequantization)
- Use `__m512`, `__m512bh`, `__m512i`, and `__mmask16`/`__mmask32` directly for:
  - Register-tiled `tinygemm_kernel` (`ROWS x COLS` accumulators held in ZMM registers, `BLOCK_N = 32` -> `COLS = 2`).
  - In-register VNNI transposes (`transpose_16x16_32bit`, `transpose_2x32_16bit`).
  - Low-bit weight/KV dequantization (`CVT_FP8_TO_BF16*`, `CVT_MXFP4_TO_BF16`, `VPMULHRSW` fixed-point scale folding). Check `vec_pack.h` first before writing new dequant helpers — e.g., `mm512_load_vec` already provides bit-exact 32-elem FP8 E4M3 -> scaled BF16 loading via `CVT_FP8_TO_BF16_EXACT`.
- **Avoid `vdivps` on hot paths**: use `_mm512_rcp14_ps` (via `_mm512_rcp14_sigmoid_ps`, `_mm512_rcp14_silu_ps`, `fast_sigmoid`, `fast_silu`) and fast exp (`_mm512_exp_u20_ps`, `_mm512_fexp_u20_ps`).
  - **Precision boundary (`fla.cpp`, `#62804`)**: degree-3 `_mm512_fexp_u20_ps` is suitable for BF16/softmax outputs, but for FP32 recurrent state updates checked at tight tolerances (e.g., KDA gate `atol=2e-5`), degree-3 error can reach `~3.8e-5`; use degree-5 `_mm512_exp_u20_ps` paired with `_mm512_rcp14_nr_ps` instead.
  - **Factored exponential differences (`fla.cpp`, `#62804`)**: when a chunk's cumulative gate span is `<= 152.0f` (FP32 normal range), factor `exp(g[i] - g[j]) = exp(g[i] - g_ref) / exp(g[j] - g_ref)` via `_mm512_rcp14_nr_ps` to reduce $O(C^2)$ triangular decay exps to $O(C)$, with a midpoint-referenced `BC=64`/`BC=32` fast path and `BC=16` fallback for extreme spans.
- **Fast `exp2` via `vscalefps` + underflow-assist pitfall** (`flash_attn.h`, `#61366`): in softmax (`x <= 0`), hoist `log2(e)` into `sm_scale * kLog2e` and evaluate $2^x$ with `_mm512_roundscale_ps` + degree-3 minimax Horner + `_mm512_maskz_scalef_ps` (4-way unrolled). Always clamp `x >= -126.f` and zero lanes `< -126.f` with `maskz` so `vscalefps` stays strictly normal — clamping at `-150.f` feeds subnormal/underflow exponents into `vscalefps` and triggers microcode assists (`5%–10%` slowdown on sparse/masked rows).

---

## 4. Compile-Time Unrolling & Dispatch Macros (`common.h`)

### 4.1 `Unroll<N>` vs `#pragma GCC unroll`
- Use **`Unroll<N>{}([&](auto i) { ... })`** (defined in `common.h` with `ALWAYS_INLINE` and `std::integral_constant<int, i>`) whenever the loop index **must** be a compile-time constant:
  - Name the compile-time unroll trip counts `ROWS` / `COLS` (e.g., `constexpr int COLS = BV / 16;`, `__m512 kv[COLS]; Unroll<COLS>{}(...)`) rather than ad-hoc names like `NVEC`.
  - Indexing register arrays (`__m512 vc[ROWS * COLS]`, `__m512bh vb[COLS]`) — a runtime index forces the compiler to spill the array to the stack.
  - Microkernel `ROWS x COLS` load/compute/store stages.
  - Fixed-size VNNI transposes (`Unroll<KB * NB>`), `4x4` Sinkhorn/mix loops (`Unroll<4>`), and `BC=16` sub-chunk loops.
  - Compile-time triangular masking (`if constexpr (col <= row)`).

```cpp
__m512 vc[ROWS * COLS];
Unroll<ROWS * COLS>{}([&](auto i) { vc[i] = _mm512_setzero_ps(); });
// ...
Unroll<ROWS * COLS>{}([&](auto i) {
  constexpr int row = i / COLS;
  constexpr int col = i % COLS;
  vc[i] = _mm512_dpbf16_ps(vc[i], va[row], vb[col]);
});
```

- Use **`#pragma GCC unroll 4`** (or `8`) for sequential loops with runtime trip counts (vectorized elementwise loops, scalar tails, K-loops).

### 4.2 Dispatch outside hot loops
Use `common.h` dispatch macros **at the entry or outer level** so inner kernels specialize via `if constexpr` with zero branch overhead:
- `AT_DISPATCH_BOOL(cond, name, ...)` / `AT_DISPATCH_BOOL2(c1, n1, c2, n2, ...)`
- `CPU_DISPATCH_ISA(...)` (selects `CpuIsa::AVX10_2` vs `CpuIsa::AMX` outside hot loops)
- `CPU_DISPATCH_PACKED_TYPES(dtype, ...)` (`bf16`, `fp16`, `int8`, `fp8_e4m3fn`, `uint8`)
- `AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(scalar_t, type, name, ...)`
- `CPU_DISPATCH_FLOATING_TYPES_EXT(type1, type2, ...)` / `CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(type1, type2, ...)`
- **Uniform dispatch & `scalar_t` / `param_t` convention**: keep dispatch style uniform within a file using `common.h` macros (`scalar_t` for primary inputs/activations, `param_t` for weights/biases/secondary params like `A_log` or `g`). For BF16-only kernels using `CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT`, guard with `if constexpr (std::is_same_v<scalar_t, at::BFloat16>) { ... } else { TORCH_CHECK(false, ...); }` rather than mixing custom per-file dispatch macros or `if (dtype == ...)` branches.
- **Prefer `LAUNCH_*_KERNEL(...)` macros and direct nesting over generic lambdas**: avoid `auto launch = [&]<int BLOCK_M, int BLOCK_N>()` or extra `auto dispatch_foo = [&]<typename scalar_t>()` wrappers. Define a scoped `LAUNCH_*_KERNEL(...)` macro (with `#undef` right after the dispatch branches, as in `extend.cpp` / `flash_attn.cpp`) and inline `AT_DISPATCH_BOOL*` directly inside `AT_DISPATCH_REDUCED_FLOATING_TYPES` / `AT_DISPATCH_*`.
- **Avoid template parameter bloat; pass small indexing lambdas when appropriate**: do not multiply boolean template parameters (`IsPaged`, `IsPow2PageSize`, `HasRope`, `IsGroup128`, ...) for memory-bandwidth-bound kernels where runtime branches are free or a caller-supplied `OffsetFn&&` lambda (e.g., flat vs pow2-paged vs general-paged row offset) achieves zero-overhead specialization cleanly.

---

## 5. Workspace & Temporary Buffer Rules (`workspace.h`)

### 5.1 Stack vs. `cpu::Workspace`
- **OpenMP thread stack (`alignas(64)`)**: use for small, compile-time-sized per-thread tiles (`<= 16–32 KB/thread`, e.g., `alignas(64) float Ctmp[BLOCK_M * BLOCK_N]` = 4 KB). Gives L1D residency and zero pointer indirection.
- **`cpu::Workspace`**: use for all runtime-sized or large scratch (`B_tmp`, `dqB_tmp`, `A_tmp`, `ic1`/`ic2`, quantized `Aq`/`As`/`Azp`, alignment buffers).
  - **Never** allocate large scratch per call with `at::empty(...)`: allocations >32 MB trigger glibc `mmap`/`munmap` and page-fault churn on every decode step.

### 5.2 Reservation order: M-invariant first, M-dependent second
Always reserve buffers in a single `cpu::Workspace` in this exact order:
1. **M-invariant** per-thread buffers first (`B_tmp`, `dqB_tmp`, `A_tmp`).
2. **M-dependent** buffers second (`align`, `ic1`, `ic2`, `Aq`, `As`, `Azp`).
3. Call `ws.allocate()` **once**, then extract typed pointers with `ws.ptr<T>(off)`.

```cpp
cpu::Workspace ws;
// 1. M-invariant per-thread scratch first (fixed VA across dynamic M -> NUMA + TLB locality)
const size_t off_B = ws.reserve_bytes(num_threads * btmp_bytes_per_thread);
const size_t off_A = ws.reserve<uint8_t>(num_threads * BLOCK_M * K);
// 2. M-dependent scratch second
const size_t off_ic1 = ws.reserve<at::BFloat16>(M * topk * N);
const size_t off_Aq = ws.reserve<uint8_t>(M * K);
const size_t off_As = ws.reserve<float>(M);
ws.allocate();

void* B_tmp = ws.ptr<void>(off_B);
uint8_t* Aq = ws.ptr<uint8_t>(off_Aq);
```

### 5.3 First-touch & working-set sizing
- **Do not `memset` on the main thread**: let OpenMP worker threads first-touch their own slices to preserve NUMA locality.
- **Wave-tiling / full fusion**: when an algorithm needs multi-stage intermediates (e.g., GDN/KDA prefill), tile across waves so the temp working set stays L3-resident (`<= 16–24 MB`, below glibc's 32 MB `mmap` threshold), or fully fuse into per-thread stack buffers (`0 MB` global temp) when outer parallelism already saturates threads.

---

## 6. Kernel Entry Checks (`common.h`)

Validate inputs systematically at every `*_cpu` entry point before allocating outputs or entering parallel regions:

1. **Device & contiguity — never call `.contiguous()` or `.to(dtype)` in entry points**:
   - SGLang is an LLM serving engine, not generic PyTorch: caller layouts and dtypes are fixed. Calling `.contiguous()` or `.to(at::kFloat)` in `*_cpu` silently allocates and `memcpy`s on hot decode/prefill paths.
   - Use `CHECK_INPUT(x)` (`CHECK_CPU` + `CHECK_CONTIGUOUS`) for contiguous inputs/weights, or
   - Use `CHECK_LAST_DIM_CONTIGUOUS_INPUT(x)` and index by stride inside the kernel when outer dims may be strided (e.g., views/slices from fused projections like `mixed_ba.split` / `fused_states.split`, norm, RoPE, linear attention).
2. **Rank**: `CHECK_DIM(d, x)` or `CHECK_INPUT_ND<2, 3>(x)`.
3. **Shape + dtype + contiguity in one call**:
   - `CHECK_INPUT_SHAPE_DTYPE<false>(weight, {expected_dim}, expected_dtype)` (use `<true>` for last-dim-contiguous-only).
4. **Invariants & alignment**: `CHECK_EQ`, `CHECK_GT`, `CHECK_GE`, and `TORCH_CHECK(head_size % 32 == 0, ...)` for SIMD/VNNI multiples.
5. **Optional tensors**: validate only when `.has_value()`, then extract raw pointer via `conditional_data_ptr<T>(opt)`.
6. **Empty-input early return**: if `num_tokens == 0` / `M == 0`, return the properly shaped empty output tensor immediately before launching OpenMP or touching `cpu::Workspace`.
7. **No redundant `RECORD_FUNCTION`**: PyTorch's `TORCH_LIBRARY_IMPL` registration in `torch_extension_cpu.cpp` already records ops for profiling automatically; omit manual `RECORD_FUNCTION(...)` calls in `*_cpu` entry points.

### 6.1 LLM Serving != PyTorch (design defaults)
- **Specialize to real consumer contracts**: hardcode single-value model constants (e.g., `D == Dv == 128`, `CHUNK_SIZE == 64`, `BF16` activations, fixed `dt_bias` dtype per op) and enforce them via `TORCH_CHECK` at entry; avoid generic Cartesian dtype/dim templates that no served model calls.
- **Zero hidden copies or heap churn**: no `.contiguous()`/`.to()` in entry points; keep small per-thread scratch on the stack and large scratch in `cpu::Workspace`.
- **Small-batch / high-TP parallelism**: on Xeon decode or TP4/TP8 prefill, `B * H < num_threads` is common; split across `Dv`/`K`/`N` or fuse stages rather than assuming training-scale `B * H`.
- **Inference-only aliasing & varlen**: embrace in-place pool/state updates (`state`, `out`, KV/SSM cache), packed varlen `[1, total_tokens, ...]` + `cu_seqlens` + `-1` padding sentinels, and fast SIMD approximations (`_mm512_fexp_u20_ps`, `_mm512_rcp14_nr_ps`) with lightweight numerical guards.

---

## 7. `CPU_CAPABILITY_AVX512` & Dtype Policy

- `CPU_CAPABILITY_AVX512` is defined in `vec.h` when `__AVX512F__ && __AVX512BF16__ && __AMX_BF16__` are enabled.
- **Non-AVX512 platforms are not a priority**: for AMX/AVX-512 kernels, guard the implementation with `#if defined(CPU_CAPABILITY_AVX512)` and provide concise `#else` stubs that fail fast rather than maintaining slow, complex scalar fallbacks:

```cpp
#if defined(CPU_CAPABILITY_AVX512)
// ... full AVX-512 / AMX implementation ...
#else
at::Tensor my_op_cpu(const at::Tensor&, ...) {
  TORCH_CHECK(false, "my_op_cpu: requires CPU_CAPABILITY_AVX512!");
}
#endif
```

- **FP16 is optional**: BF16 is the primary Xeon serving dtype (with FP32 for states, scales, and select weights). Omit `at::Half` when a kernel has no real FP16 user on Xeon (e.g., `MHC_DISPATCH_BF16_AND_FLOAT` in `mhc.cpp`, BF16-only `chunk_kda_cpu` in `mamba/fla.cpp`) to keep code simple and avoid unnecessary template instantiations.

---

## 8. Commenting & Naming Conventions

### 8.1 Top-of-file `/* NOTE: ... */` block
Place a concise architecture summary **below `#include` headers and above `namespace {`** (never above `#include`) using a `/* ... */` block comment starting with `NOTE:` (do **not** use `// [NB]:`, as `.claude/rules/comment-style.md` only permits `NOTE:` and `TODO(<handle>):` tags), documenting:
- Specializations, dispatch regimes and thresholds, and why each path exists.
- Memory layouts (especially VNNI-2 / VNNI-4 packing transformations).
- Key fusion and buffer-reuse decisions.

```cpp
/*
 * NOTE: CPU mHC (Manifold-Constrained Hyper-Connections) Kernels
 *
 *  * Specialized for N = hc_mult = 4 (M_out = 24 <= BLOCK_N = 32, NB = 1).
 *  * Dispatch across 3 regimes by num_tokens:
 *    - Path A (num_tokens >= 128, BF16): BF16x2 compensated AMX-BF16 BRGEMM.
 *    - Path B (16 < num_tokens < 128, or FP32): AVX-512 4x4 register-tiled GEMM.
 *    - Path C (num_tokens <= 16, decode): Split-K across threads.
 */
```

### 8.2 Entry function tensor shapes & PyTorch semantics
Above every public `*_cpu` entry point, document each tensor's shape (and dtype/contiguity when relevant) plus a 1-line PyTorch formula if non-obvious:

```cpp
// Gemma4RMSNorm: with_scale ? norm(x) * (weight + scale_shift) : norm(x)
// input : {batch_size, hidden_size} or {batch_size, seq_len, hidden_size}
// weight: {hidden_size}
at::Tensor gemma4_rmsnorm_cpu(at::Tensor& input, at::Tensor& weight, double eps, double scale_shift, bool with_scale)
```

### 8.3 Variable & stride naming
- **Strides**: `<tensor_prefix>_stride<DimLetter>` — e.g., `q_strideB`, `q_strideS`, `q_strideH`, `q_strideD`, `k_strideS`, `i_strideB`, `i_strideT`, `g_strideT`, `g_strideH`, `v_strideT`, `v_strideH`, `q_out_strideB`.
- **2D leading dimensions**: `lda`, `ldb`, `ldc`, `ld_src`, `ld_dst`.
- **Tile sizes & counts**: `BLOCK_M`, `BLOCK_N`, `BLOCK_K` (tile sizes); `MB`, `NB`, `KB` (block counts); `mb`, `nb`, `kb` (block indices); `mb_start`, `mb_size`, `nb_start`, `nb_size`.
- **GEMM kernel naming**: name register-tiled AVX-512 microkernels `tinygemm_kernel_nn` / `tinygemm_kernel_nn_2n` (avoid redundant `small_m` suffixes — `tinygemm_` already implies small `M`) and top-level dispatch helpers `<dtype>_scaled_mm_kernel_impl` (matching `gemm_fp4.cpp`, `gemm_fp8.cpp`, `gemm_int4.cpp`).
- **Multi-arg microkernel / BRGEMM calls**: annotate arguments inline (`/* M */ m_size, /* N */ n_size, /* K */ K, /* lda */ lda, ...`).

---


### 9.1 AMX BRGEMM vs. AVX-512 TinyGEMM vs. Split-K
- Standard AMX tile block: `BLOCK_M = 32` (`2 * TILE_M`), `BLOCK_N = 32` (`2 * TILE_N`), `TILE_K = 32` (BF16) or `64` (INT8).
- Dispatch to `at::native::cpublas::brgemm(...)` when `M` exceeds the break-even threshold (`can_use_brgemm<T>(M)`, e.g., `M > 4`, or `M > 8` for INT4 W4A8 MoE).
- **Align BRGEMM `N`, `K`, and head dims (`D`/`Dv`) to multiples of 16** (`flash_attn.cpp`, `#61366`): non-16-aligned dimensions or tail blocks (e.g., `D = 72` or SigLIP2 tail `n_size = 217`) hit oneDNN AMX BRGEMM slow paths (`2x–3x` cliff). Zero-pad tails to 16 in packed/scratch buffers while keeping softmax/epilogue limited to true valid lengths.
- **Arbitrary `OC > 0` skinny linear tails (`gemm.cpp`, `#63118`)**: for 2D BF16/FP16 VNNI-2 weights with non-16-aligned `N`, use masked AVX-512 `tinygemm_kernel_nn_remainder` (with a dedicated `N == 1` dot-product fast path) for small/medium `M`, and zero-pad the tail block for AMX BRGEMM only when `M >= 256 && tail_n > 1` (padding `N == 1` to 16 cols wastes 15/16 compute and regresses ~2x vs dot-product).
- **Always call `at::native::cpublas::brgemm_release()`** at the end of every parallel region that uses BRGEMM (releases AMX tiles so subsequent AVX-512/context-switch code does not pay tile-save penalties).
- For small `M` (`M <= 4..8`), register-tiled AVX-512 `tinygemm_kernel` (`ROWS x COLS` ZMM accumulators, 2-way K-unroll for `ROWS <= 2`, `BLOCK_N = 8` for `M == 1` FP32 weights) avoids AMX tile-config overhead and beats BRGEMM.
- For small `M` with very large `K`, Split-K across threads (`parallel_for_2stage`) prevents core starvation.

### 9.2 BF16x2 compensated AMX-BF16 BRGEMM (`#60044`, `#63118`)
When an FP32 weight must run on AMX-BF16 with FP32-like accuracy (e.g., `mhc.cpp`, `gemm_fp32.cpp`):
- Split weight into `hi = bf16(w)` and `lo = bf16(w - float(hi))` via vectorized `_mm512_cvtneps_pbh`, packed in **`[NB, 2, K/2, BLOCK_N, 2]`** so `B_hi` and `B_lo` stay adjacent per `nb` (avoiding power-of-two L2 set aliasing such as `256 x 2048` that occurs with `[2, NB, ...]`).
- Accumulate `brgemm(hi, add_C=false)` + `brgemm(lo, add_C=true)` into FP32; when `MB * NB < num_threads && K >= 2560`, run AMX Split-K via `parallel_for_2stage` (`>= 512` K per split) to saturate cores at medium `M` (`64..128`).

### 9.3 Weight & KV prepacking (`cpu::WeightCache` & cost-model global prepack)
- **Lazy weight prepacking (`weight_cache.h`, `#60044`, `#63118`)**: when small weights arrive in standard row-major layout and need VNNI prepacking without model-side plumbing, use `cpu::WeightCache::get_or_pack(weight, pack_fn)` (`std::shared_mutex`, `c10::weak_intrusive_ptr<c10::StorageImpl>` against ABA false hits, and `version_counter` auto-invalidation).
- **Cost-model global VNNI-2 prepack + GQA KV-head grouping (`flash_attn.cpp`, `#61366`)**: when activations (like K/V) are reused across multiple Q blocks and GQA query groups, gate a single-pass parallel prepack on `effective_reuse >= 2.0` and a memory cap (e.g., `<= 256 MB`), and order outer compute loops by `(head_kv_id, group_id, mb)` so each core keeps one KV head hot in L2
- Uses `std::shared_mutex` (shared lock on cache hit), `c10::weak_intrusive_ptr<c10::StorageImpl>` (prevents ABA false hits after free+realloc), and PyTorch's `version_counter` (auto-invalidates on in-place weight updates).

### 9.4 Fusion & eliminating intermediate materialization
- **Fuse activation into GEMM epilogue** (`#57155`): apply `silu_and_mul` / `swiglu` directly on the `Ctmp` tile in MoE Stage-1 so `ic0` (`[M * topk, 2 * N]`) is never allocated or streamed to memory.
- **Fuse VNNI packing with elementwise/decay ops** (`#60096`): e.g., `pack_vnni2` simultaneously packs FP32 -> BF16 VNNI-2 and updates `src *= exp(g_last)`; `apply_beta_pack_vnni2_kernel` fuses beta scaling + VNNI-2 pack.
- **Fuse adjacent BRGEMMs sharing an operand** (`#60096`): lay out `[w; qg]` contiguously so `[w; qg] @ S` executes as a single AMX BRGEMM; similarly `[q; k] @ k^T` as one BRGEMM.
- **Fuse across residual boundaries while L2-hot** (`#60044`): compute `cur_residual[tb:tb+m_blk]` in `mhc_fused_post_pre_cpu` and feed it immediately into the next BRGEMM while still in L2.
- **Update FP32 state in-place with AMX-BF16**: `C(FP32) += A(BF16) @ B(BF16)` via `brgemm(..., /* add_C */ true, ...)`.

### 9.5 Quantized GEMM / MoE (`#57155`, `#62121`, `#62369`)
- **Target AMX-INT8 (2x peak throughput over AMX-BF16)**: use `K_BLOCK = 512` (multiple of AMX-INT8 `TILE_K = 64` and weight group size `32`) grouped asymmetric `uint8` activation quantization with block-level `sum_q` compensation (`MXFP4_W4A8_INT8`, `INT4_W4A8`).
- **Fold fine-grained group scales (`g <= 64`)**: fold per-group INT4 scales into `K_BLOCK = 512` via `int16` fixed-point multipliers (`VPMULHRSW`) to avoid per-group BRGEMM epilogues and cut compensation bandwidth 16x.
- **Fuse final `kb` epilogue & hoist tile-invariant loads** (`gemm_int4.cpp`, `gemm_fp4.cpp`, `#62121`, `#62369`): unify `accum` + `finalize` via compile-time `<first_kb, last_kb, has_bias>` flags so `Bcomp`/`Bs`/`bias` load once per tile and the last `kb` writes directly to `C` without a `Ctmp` round-trip (in-place on `C` when `out_t == float && ldc == BLOCK_N`).
- **Avoid store-to-AMX-load stalls on small-K unpacked tiles (`moe_int4.cpp`, `moe_fp4.cpp`, `moe_fp8.cpp`, `#62369`)**: AMX `tileloadd` cannot forward from the core Store Buffer. When a per-thread unpacked `Btmp` tile is small (e.g., MoE Stage 2 `IC = 256..384` -> `8..24 KB`), AVX-512 unpacking into `Btmp` immediately before `brgemm` stalls AMX ~3.5x. On prefill (`M * topk >= 8 * E`), reuse M-invariant `B_tmp` (bounded by `512 MiB` and `kMaxCachedWorkspaceBytes`; zero decode RSS) to pre-unpack active BRGEMM Stage 2 `w2` experts once in parallel so Stage 2 reads `B_tmp` read-only (`1.36x–1.52x` on Gemma-4 / Qwen3.6 TP2 across INT4/MXFP4/FP8). Do **not** globally pre-unpack large-K Stage 1 `w1` (2x larger, >90 KB/tile drains the Store Buffer before `brgemm` reads `kb=0`; global pre-unpack regresses due to L3/DRAM traffic).
- **Dual-panel 2N tinygemm for decode (`tinygemm_kernel_nn_2n`, `#62121`)**: for `M <= 4`, pairing two adjacent 32-col panels (`64` cols) halves `A` broadcasts (`vpbroadcastd`), doubles DRAM MLP, and pairs with next-group metadata prefetch + cross-panel B prefetch (`+6%–10%` on decode `bs=3..4`).
- **Streamlined activation quantization (`vec.h`, `#62121`)**: use `_mm512_cvt_roundps_epi32(..., _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)` directly instead of `_mm512_roundscale_ps` + `_mm512_cvtps_epi32`, and direct 256-bit loads / 128-bit stores to eliminate `vextracti32x8` / `vinserti128`.
- **AVX-512 Port 0 vs Port 5 balance in INT4 unpack (`#62121`)**: keep `vpunpcklbw/hbw` + `vpacksswb` (Port 5) paired with `vpmulhrsw` + `vpdpbusd` (Port 0); replacing Port 5 shuffles with `vpsllw` + `vpternlogd` overloads Port 0 and regresses decode by `10%–17%`.
- **Avoid `kb`-outer / `mb`-inner loops on large-K BRGEMM (`#62121`)**: iterating `mb` inside `kb` strides `BLOCK_M * K` (e.g., 278 KB = 68 pages at `K=8704`) per step, thrashing the 64-entry L1 DTLB and breaking hardware prefetch (`~2.8x` regression); keep `mb` outer (`loop_2d`) so each BRGEMM scans `A` sequentially along `K`.
- **Preserve strict batch invariance (`max_diff == 0`)**: compute quantization scales/zero-points strictly per-row/per-block, never across rows.

### 9.6 Cache & instruction-level hygiene
- **Software prefetching**: in weight-unpack and `tinygemm` K-loops, prefetch `PREFETCH_SIZE_K = 64` steps ahead with `_mm_prefetch(ptr + (k + PREFETCH_SIZE_K) * stride, _MM_HINT_T0)`.
- **L2 cache blocking**: use `loop_2d<T>` so B-panel reuse stays within 50% of L2.
- **Compile-time / per-row triangular masking**: mask out upper-triangular work statically (`decay_mask`, `solve_tril`) or pass per-row `valid_n` into causal diagonal softmax (`flash_attn.cpp`, `#61366`) to skip `-inf` fills and masked `exp2` work.
- **Decouple mixed-width scratch buffers** (`flash_attn.h`, `#61366`): keep FP32 `s_i` and BF16 `s_delta` in separate buffers instead of aliasing them in-place to avoid 32-bit-load / 16-bit-store forwarding stalls.
- **Pack large-stride A tiles reused across inner loops** (`flash_attn.cpp`, `#61366`): when `q_strideM` is a large power-of-two / 4 KB multiple (e.g., `32 heads * 128 * 2B = 8 KB`) and a Q block is reused across multiple KV blocks, copy it once into a 64B-aligned per-thread `q_buf` to avoid L1D set conflicts and dTLB misses (`+5%–6%`).

### 9.7 Linear Attention / State-Space Kernels (`mamba/fla.cpp`, `#62804`)
- **Adaptive `CHUNK_SIZE` under `Dv`-splitting**: when `Dv`-splitting (`NV=2/4`) duplicates $O(C^2)$ intra-chunk work across `NV` threads while shrinking the per-thread state slice into L1d (`32/16 KB`), halving `CHUNK_SIZE` (`64 -> 32`) with a `union` intra scratch buffer cuts intra FLOPs and `solve_tril` (`4x`) and keeps intra buffers 100% L1d-resident (`1.25x–1.42x` on `NV=2/4`). Keep `C=64` for `NV=1` (`64 KB` state) to amortize `pack_vnni2(S)`; `C=128` regresses `23%–36%` (+45% FLOPs/token + L1d spill).
- **Fused vs Wave-Tiled threshold scales with intra working set**: fully fused intra+inter (0 MB global temp) wins when `num_tasks >= 90% * num_threads`, but for heavier intra kernels like KDA (`~216 KB` per-thread working set), relaxing `use_fused` to `>= 70%` regresses `-37%..-52%` vs Wave-Tiled (`cpu::Workspace`, 100% core utilization on `NT * Hv` intra).
- **Fuse prefill gating & support optional `out` reuse**: folding `softplus + sigmoid` gating (`A_log`, `dt_bias`, `beta_is_raw`) with strided 2D/3D `a`/`b` and an L1d `beta_buf` eliminates a separate OpenMP barrier and `[1, T, Hv]` intermediates (`1.058x` geomean, up to `1.286x` at `T=128`), and optional `out` (`Tensor(b!)? out=None`) avoids output page-fault overhead (`1.11x` geomean, up to `1.30x`).
- **2-step register-fused WY block for linear-chain multi-step verify (`delta_rule_chain_wy2`)**: for `steps >= 2` linear chains (MTP verify), projecting `src_state` against 2 steps in Pass 1 and evolving `S0 -> S1 -> S2` in ZMM registers in Pass 2 with non-interleaved full-row (512 B) stores halves state read passes (`1.11x–1.23x` on TP2/4/8) while keeping a dedicated single-step decode fast path (`1.001x`).
  - **Pitfalls ruled out**: (a) `_mm512_stream_ps` bypasses the 504 MiB socket L3 and regresses L3-resident TP1/2/4; (b) 4-step half-row WY loses to 2-step full-row WY due to half-row striding and 4-way cache-set aliasing.
- **Dedicated `intel_amx` backend over `is_cpu()` branches**: expose CPU GDN/KDA kernels via `CpuGDNKernel`/`CpuKDAKernel` (`defers_prefill_gates=True`) under `--linear-attn-backend intel_amx` (defaulted for non-ARM64 CPU in `platform_hook.py`) rather than adding `is_cpu()` hooks inside Triton wrappers.

---

## 10. Pre-PR Checklist

Before submitting a Xeon CPU kernel change:
- [ ] Top-of-file `/* NOTE: ... */` block + tensor shape / PyTorch semantics comments above every `*_cpu` entry point.
- [ ] Stride variables follow `<prefix>_stride<Dim>` naming; tile sizes/counts use `BLOCK_M`/`BLOCK_N`/`MB`/`NB`.
- [ ] Entry checks cover device, contiguity, rank, shape, dtype, alignment, optional tensors, and `num_tokens == 0` early return.
- [ ] `cpu::Workspace` used for runtime/large scratch (M-invariant reserved first, M-dependent second, no main-thread `memset`); small fixed tiles (`<= 16–32 KB`) use `alignas(64)` stack buffers.
- [ ] Every parallel region calling `cpublas::brgemm` calls `cpublas::brgemm_release()` before exiting.
- [ ] `#if defined(CPU_CAPABILITY_AVX512)` has a clean `#else` `TORCH_CHECK(false, ...)` stub. or `python/sglang/kernels/ops/...`). For `sglang/kernels/ops/` dispatch, gate with module-level `_is_cpu = is_cpu() and cpu_has_amx_support()` and `if _is_cpu: import sgl_kernel` (matching CUDA/XPU platform gates rather than per-call `tensor.is_cpu` checks
- [ ] Registered in `torch_extension_cpu.cpp`, `CMakeLists.txt` (if new `.cpp`), and Python wrapper (`python/sglang/kernels/aot/python/sgl_kernel/`).
- [ ] Unit tests in `test/registered/cpu/` cover all dispatch regimes (tiny/small/medium/large `M`, non-aligned tails, empty input, strided inputs if supported) plus benchmark numbers for perf PRs.
