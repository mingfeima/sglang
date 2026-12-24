# Performance & Kernel Placement (CPU / XPU)

Pillar 3 of the Intel review skill. Enabling that only wires Python without the
right kernel is correctness-at-best, often a **perf regression** vs the intended
path.

## Where kernels live

| Platform | Kernel tree | Package / pin |
|---|---|---|
| **CPU (AMX)** | **In-tree** `python/sglang/kernels/aot/csrc/cpu/` (+ `pyproject_cpu.toml`) | Built with SGLang CPU / Xeon image |
| **XPU** | **Out-of-tree** [sgl-project/sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) | `python/pyproject_xpu.toml` pins `sglang-kernel-xpu` wheel |
| CUDA | In-tree `python/sglang/kernels/{aot,jit}/` | Separate from Intel |

Never assume an sglang Python PR alone ships XPU kernels. Never put XPU kernels
into `python/sglang/kernels/aot/csrc/cpu/`.

PRs **inside** sgl-kernel-xpu use the lighter review:
[sgl-kernel-xpu-review.md](sgl-kernel-xpu-review.md) (perf, simplify, FA/FlashInfer).

## What to look for in a PR

### Claims vs reality
- PR says “faster / fused / AMX / XPU kernel” → must touch the kernel tree above
  **or** link a paired kernel PR / pin bump.
- Python-only change that still calls `forward_native` / generic PyTorch →
  **no kernel win**; flag as correctness enablement only, or request kernel work.
- XPU kernel call sites referencing new ops without updating the `sglang-kernel-xpu`
  pin in `python/pyproject_xpu.toml` → runtime miss or fallback.

### CPU (`python/sglang/kernels/aot/csrc/cpu/`)
- New/changed `.cpp` ops registered in `interface.cpp` / CPU op binding
- Weight pack / AMX tile constraints still hold (OC%16, IC%32, etc.)
- Hot path still reaches `torch.ops.sgl_kernel.*` (or the project’s CPU op API),
  not an accidental Python loop
- Xeon CI (`pr-test-xeon.yml`) or a local bench covers the op; microbench numbers
  in PR body when claiming speedup

#### DMR / Xeon Gen 7 (AVX10.2 / AMX-FP8) feature integration
- **Single-binary multi-gen dispatch & build gates:** A DMR-compiled binary must
  cover both DMR and GNR (GNR strips DMR features at compile time), dispatching
  at runtime via a cached platform flag (single `if-else`). Under portable
  `-march=x86-64-v4` builds, functions using new intrinsics (e.g. AMX-FP8) need
  function-level `__attribute__((target("amx-fp8")))` so `#if defined(...)`
  guards are not silently disabled. Keep code gate macros, `CMakeLists.txt`
  definitions, and PR descriptions aligned so feature checks do not always
  evaluate to `false`.
- **Reuse `CPU_DISPATCH_ISA`:** AVX10.2 and AMX-FP8 appear on the same Xeon
  generation (Gen 7 / DMR). Do not add a separate dispatch layer per ISA—extend
  `CPU_DISPATCH_ISA` with a single Gen 7 probe and cached runtime check covering
  both `avx10.2` and `amx-fp8` CPUID bits (keeping non-AMX CPUs safe), using
  unified enum naming (e.g. `enum class CpuIsa { AMX, AMX_FP8 };`). Always hoist
  `CPU_DISPATCH_ISA` outside `at::parallel_for` / per-row hot loops.
- **Unified op interface & file layout:** Keep a single public op entry point
  (e.g. `fp8_scaled_mm_cpu`) and dispatch internally by ISA (renaming the prior
  implementation to an internal helper such as `fp8_w8a16_scaled_mm_cpu`). Avoid
  parallel public ops, generation branches in Python layers, thin Python dispatch
  wrappers (call `torch.ops.sgl_kernel.*` directly), duplicate op aliases, and
  redundant fake-op registration flags in `cpu_graph_runner.py`. Keep CPU GEMM
  files organized one file per dtype (e.g. merge small W8A8 helpers into
  `gemm_fp8.cpp` instead of adding a separate translation unit).
- **Reuse existing helpers & keep semantics consistent:** Route FP8 conversions
  through `CVT_FP32_TO_FP8` / `CVT_FP8_TO_BF16` instead of raw intrinsics or
  `at::_to_copy` fallbacks, and match existing scale semantics (e.g.
  `scale == 0.f ? 0.f : 1.f / scale`, no unmotivated `eps` floor). Reuse
  `AT_DISPATCH_BOOL`, `AT_DISPATCH_REDUCED_FLOATING_TYPES_AND`, and
  `load_float_vec`; do not place `at::vec::Vectorized` helpers in `common.h`
  (which does not include `vec.h` and can silently fall back by include order).
  Keep local macros in the owning `.cpp`, drop dead code / duplicate macro
  definitions, extend existing CPU-capable Python helpers instead of cloning
  `*_cpu` copies, and avoid temporary workarounds (e.g. bucket mapping) when a
  root-cause perf fix exists.
- **Correctness, bounds & fallback parity:** Use `TORCH_CHECK(...)` instead of
  `assert(...)` for shape/dtype validation in release builds. Guard SIMD loops
  against out-of-bounds reads/writes (e.g. `i + 32 <= len`, not `i < len`).
  Index inputs via strides and explicitly check last-dim contiguity. Keep
  behavior identical (e.g. `bias` addition) across the AVX512 main loop, scalar
  tail, and non-AVX512 `#else` fallback.
- **Validation & concise tests:** When replacing or accelerating a prior-gen
  path (e.g. W8A8 vs. W8A16), require accuracy and speed comparisons with
  hardware, dtype, representative shapes, and methodology. Consolidate
  overlapping unit tests into concise parametrized cases covering key axes
  (dynamic/static, small-M/large-M, bias, strided inputs, `torch.compile`).

### XPU (sgl-kernel-xpu repo)
- Linked kernel PR / commit SHA; `pyproject_xpu.toml` pin updated in the same
  or clearly ordered PR
- Docker / `intel/sglang-dev` image implications if the CI image embeds the pin
- No CUDA wheel / wrong triton pulled in while bumping deps for “perf”

### Shared SRT performance footguns
- Disabling overlap / graph / cuda-graph flags globally while enabling Intel
- Extra host↔device copies, syncs, or dtype casts on the Intel branch that CUDA
  does not pay
- Page-size / block-size choices that tank KV bandwidth on `intel_xpu`
- Falling back to `triton` / native when `intel_xpu` / AMX was supposed to run
  (silent perf cliff)

### XPU CPU/device synchronization (required for every XPU PR)

Check changed Python wrappers, shared callers, and SYCL/C++ kernels, not only
PRs claiming a speedup. Trace each suspicious value's device and consumers;
report concrete file/line evidence, frequency (once per batch vs every layer,
decode step, or request), and whether the PR adds the cost relative to baseline.

| Pattern | What to verify |
|---|---|
| `int(t)`, `float(t)`, `bool(t)`, `.item()`, or a Python `if` on a device tensor | Extracting a device scalar for host control flow requires its value on the host and synchronization. `int(cu_seqlens[-1])` is a typical hidden D2H; indexing `cu_seqlens[-1]` alone is not. |
| `.cpu()`, `.to("cpu")`, `.tolist()`, device data used in logging/assertions | Host transfer and when the CPU actually consumes the result; do not assume an asynchronous copy eliminates a later wait. |
| `q[valid]`, `masked_select`, `nonzero`, or other data-dependent output shapes | Boolean compaction commonly needs a device-computed count on the host to allocate its output. Check the actual XPU implementation/version rather than asserting that every indexing operation synchronizes. Inspect masked scatter separately. |
| `torch.xpu.synchronize()`, stream/event synchronization, SYCL queue/event `.wait()` / `.wait_and_throw()`, blocking copies | Whether the wait is necessary for correctness or unnecessarily serializes work; distinguish host waits from device-side event dependencies. Do not remove required ordering. |

`q.shape[0]`, `.numel()`, and fixed-size tensor views normally read host metadata,
not device values. GPU-only subtraction/comparison to build a mask is not by
itself a host read. Avoid false positives based only on API spelling.

**Padded attention example:** comparing `q.shape[0]` with
`int(cu_seqlens[-1])` adds a scalar read even for an unpadded multi-image batch.
On the padded branch, `q[valid]`, `k[valid]`, and `v[valid]` add dynamic
compaction, allocations and memory traffic, followed by output scatter.
Removing only `int()` does not resolve the entire performance concern.

**SYCL Graph is not an automatic fix:**
- Separate Python/dispatch/launch savings from host reads, dynamic allocation,
  and device memory traffic. Device-dependent host branching or output shapes
  may be unsupported during capture; verify the exact implementation.
- Check per-replay work outside capture: a scalar read before each replay
  still synchronizes. Successful capture alone is not evidence of no overhead.
- Ask for capture/replay validation and an XPU trace or before/after measurement
  covering the affected path (e.g. mixed image lengths and multiple layers).
  Use host wall-clock timing with appropriate boundary synchronization as well
  as device timing; device-only kernel timings can miss host stalls.

Prefer preparing lengths/indices once outside the layer loop (from existing
host metadata where possible), fixed-size `index_select`/scatter with reusable
buffers, or padded offsets plus device lengths when the backend supports them.
These are alternatives to validate, not universal fixes: preserve padding/output
semantics and check graph shape/address constraints and kernel limitations.

Report confirmed avoidable hot-path synchronization as a performance finding
even without a speedup claim. Request evidence when backend behavior is uncertain;
do not invent measured regressions or claim graph removes a sync without proof.

## Perf evidence expectations

| Change type | Minimum evidence |
|---|---|
| Pure wiring / correctness | State “no perf claim”; OK without bench |
| Perf optimization (any platform) | **Required:** before/after benchmark in PR body (hw, shapes, metric). Missing → block |
| New CPU kernel | Bench on Xeon (or kernel unit bench) + UT covering the op |
| New XPU kernel | Bench on BMG/Arc + kernel-repo PR link + pin + UT |
| Default backend / graph change | Latency/throughput note; watch CUDA CI for collateral |

If the PR body claims speedup with no numbers → 🔴.
If the diff is not covered by existing tests and UT is not updated → 🔴.

## Review output hint (中文)

单开 **「性能 / kernel」**：

- kernel 落点：CPU in-tree path / XPU 外仓 PR+pin / 仅 Python
- 是否真走到加速路径（还是 native fallback）
- 对 CUDA/其他 device 热路径有无额外开销
- 证据：数字 / “无 perf 宣称”
