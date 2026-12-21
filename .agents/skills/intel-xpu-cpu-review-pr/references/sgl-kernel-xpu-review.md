# sgl-kernel-xpu PR Review

Use when the PR is in **https://github.com/sgl-project/sgl-kernel-xpu**
(not the main sglang tree). Do **not** run the full sglang Intel checklist —
skip CUDA/HIP enabling parity, ServerArgs, cookbook, Intel CI flake theater
unless the PR clearly changes a public op signature that sglang calls.

Use the common workflow, existing-implementation/convention check, merge-readiness
gate, bilingual brevity, and maintainer verdict (`APPROVE | COMMENT | REQUEST
CHANGES | BLOCKED`) rules in [SKILL.md](../SKILL.md). Check this repo's title
gate if present; do not impose sglang's title syntax or Intel CI labels. Do not
refuse to review or auto-Return solely because PR template prose is incomplete —
flag concrete mismatches or missing disclosures as `[CLARIFY]`.

## Finding tags

Tag actionable findings as `[TAG] path:line — what — fix` (keep sglang CI labels
separate):

| Tag | Covers | Severity |
|---|---|---|
| `OP-n` / `TLA-1` / `SO-n` | Op coding rules, SYCL-TLA header hygiene, int64 stride/offset safety (new/changed lines) | Blocking |
| `SYNC` | Ordering, visibility, host↔device sync, workspace reuse/lifetime, graph safety | Blocking |
| `BOUNDARY` | Undeclared precondition, silent wrong result / silent skip, unaligned/tail/extreme input | Blocking |
| `NUM` | Implicit downcast, accumulation/reduction dtype or order change, undeclared bit delta | Blocking |
| `TEST` | Non-independent ref, unjustified/loose tolerance, missing `tests/run_suite.py` registration, missing graph/diff coverage | Blocking |
| `PERF` | Missing before/after bench, untargeted-case regression, unexplained `.so`/build cost | Blocking |
| `IP` | Unreleased Intel hardware codenames, features, or perf data (Protect IP) exposed on `main` | Blocking |
| `SCOPE` | Oversized PR mixing separable perf rewrites with refactor without valid split reason | Blocking / Discuss |
| `CLARIFY` | PR description contradicts code (API/dtype/counts/claims) or unclear design trade-off | Blocking / Question |
| `HINT` | Reusable helper, minor simplification, pre-existing rule violation in touched file | Non-blocking |

## Focus areas

### 1. Performance & Synchronization (`[PERF]`, `[SYNC]`)
- Is the hot path actually improved (less sync, better occupancy, fewer passes,
  better memory traffic), or just a refactor that may regress?
- Launch config: work-group / subgroup / EU mapping; shared local memory use;
  register pressure; redundant global loads.
- Prefetch / pipeline / fuse opportunities left on the table.
- Softmax / rescale / epilogue: any extra device↔host or unnecessary
  materialization of S / P matrices.
- **Always check CPU/device synchronization**, including Python wrappers and
  SYCL queue/event waits, even for correctness-only PRs. Follow the shared
  [synchronization checklist](performance-kernels.md#xpu-cpudevice-synchronization-required-for-every-xpu-pr):
  device scalar extraction, dynamic boolean compaction, per-layer/per-step
  frequency, and actual SYCL Graph capture/replay behavior. Graph use alone
  does not prove that host waits or gather/scatter overhead disappear.
- For any added/removed/moved barrier, atomic, event, side queue, or workspace
  reuse, verify producer/consumer ordering, memory scope (work-group vs global),
  participants, reuse/free lifetime, and sub-group / residency assumptions.

### 1b. Benchmark & Build Cost for Perf PRs (`[PERF]`, **BLOCK** if missing)
If the PR is (or claims to be) a **performance optimization** — faster kernel,
better tiling, fuse, less bandwidth, “X% speedup”, etc. — the author **must**
include benchmark results in the PR body (or a linked doc/comment):

- Hardware (e.g. BMG / Arc), dtype, shapes (batch/heads/seq/page), compare baseline
- Before/after numbers (latency and/or throughput) on the **same device** for both
  the **target case and representative untargeted cases**; methodology one-liner
- For flash attention or fused MoE, check against `benchmark/baseline.json` when
  present and explain any slower cases
- For new template specializations / dispatch variants, check **`.so`/wheel size
  and build time** impact against `main`
- No numbers + only hand-wavy “should be faster” → **REQUEST CHANGES / BLOCK**

Pure correctness / refactor / API-wire PRs with an explicit “no perf claim” are
exempt; if the title/body implies speedup, they are **not** exempt.

### 2. Repo Op Rules, Stride Safety, Wiring & Protect IP (`[OP-n]`, `[TLA-1]`, `[SO-n]`, `[IP]`)
Apply to **new and changed lines** (pre-existing issues in touched files are
`[HINT]` unless the PR worsens them):

- **Op coding rules (`OP-1`–`OP-7`, `TLA-1`)**:
  - `OP-1`/`OP-2`: no host↔device sync; grid/kernel choice from host-known info
    only; run on current XPU queue (side queues from torch pool joined by events).
  - `OP-3`: CuTe preferred; Collective/Kernel allowed; Device API (`*Adapter`,
    `device::`) needs a written reason and must run on the current queue.
  - `OP-4`: plain layout for inputs/outputs unless declared; weights via a
    dedicated prepack API.
  - `OP-5`/`OP-6`: all outputs/workspaces via torch allocator (`at::empty` /
    `torch.empty`); no persistent device tensors or device pointers across calls.
  - `OP-7`: respect input dtypes; no silent downcast or common-dtype cast; FP8
    operands require user scales (never default `1.0`); accumulate in FP32.
  - `TLA-1`: SYCL-TLA public headers (`include/`, `tools/util/include/`) only;
    never copy-include kernel code from `applications/` or `examples/`.
- **Stride/offset overflow (`SO-n`)**: keep tensor strides, params-struct stride
  fields, and global/paged-KV offsets (`block_id * stride`, `token_id * stride`,
  `cu_seqlens * stride`) `int64_t` so large shapes or high block IDs cannot
  overflow `int32`.
- **Scanners**: if reviewing with a local `sgl-kernel-xpu` checkout, run and
  verify hits in context (filter false positives):
  ```bash
  python3 .claude/skills/op-coding-rules/scan_op_rules.py --diff
  python3 .claude/skills/stride-overflow-safety/scan_stride_overflow.py --diff
  ```
- **Op wiring**: new/deleted ops must be consistently wired across `src/`,
  `include/sgl_kernel_ops.h`, `src/torch_extension_sycl.cc`, `CMakeLists.txt`,
  and `python/sgl_kernel/`.
- **Protect IP (`[IP]`)**: confirm no unreleased Intel hardware codenames,
  internal features, or unpublished perf data are exposed on `main`.

### 3. Boundaries & Numerics (`[BOUNDARY]`, `[NUM]`)
- **Derive boundary cases from tiling & vectorization**: unaligned tensor views
  (`storage_offset=1`), `page_size=1`, non-divisible tails, empty batch,
  `seqlen=0/1`, max head dim, GQA ratios, large block IDs, unsupported dtypes.
  Each must be handled safely or rejected via `TORCH_CHECK` at entry and tested.
- **Guard against silent wrong results**: if an out-of-range device index (e.g.
  `position` / `ragged_id`) is converted from a crash into an in-kernel skip
  (`active=false` / early `return`) that leaves stale cache bytes without an
  error or counter, flag `[BOUNDARY]` — require documenting the skip contract in
  PR Assumptions and adding a test asserting which rows are written vs skipped.
- **Numerics & implicit downcasts (`[NUM]`)**: compare base vs head types for
  changed accumulators, reductions, workspaces, and register fragments, plus
  reduction-order changes (e.g. sub-group size changes, `at::opmath_type`
  falling through to storage dtype on SYCL types). Flag implicit narrowing or
  undeclared output-bit changes with old vs new type and accuracy direction.

### 4. Can the logic be simplified & PR consistency (`[HINT]`, `[CLARIFY]`, `[SCOPE]`)
- Check the target repo's existing utils/helpers before accepting new ones. Compare
  neighboring kernel wrappers, quant/dequant helpers, fixtures, bench harnesses and
  assertions; cite the existing implementation and verify its contract before
  recommending reuse. Do not import from the separate sglang tree by accident.
- Dead branches, duplicated epilogues, copy-paste for prefill vs decode that
  could share a template.
- Over-parameterized helpers; magic constants that should be named once.
- Control flow that exists only for a debug path left enabled.
- Prefer readable structure **when it does not hurt the inner loop**; do not
  ask to “simplify” away a perf-critical specialization without a reason.
- Compare benchmark timing/statistics and output with the nearest existing bench;
  reuse suitable shared helpers (for example `_bench` emitters when present).
  Distinguish eager vs graph timing and allocation/quantization included in the
  timed region. Formatting or harmless duplication alone is a non-blocking nit.
- **PR description consistency (`[CLARIFY]`)**: check that PR body claims (e.g.
  "same public dtypes/API", net line counts, validation test counts/driver)
  match the actual PR head diff.
- **Scope (`[SCOPE]`)**: flag oversized PRs that bundle mechanical consolidation
  with independently revertable perf rewrites unless the split rationale holds.

### 5. Overlap with FlashAttention / FlashInfer — algorithm parity
When the kernel implements attention (or a close cousin: varlen, paged KV,
MLA decode, merge states, etc.), compare to the reference designs in
**FlashAttention** and **FlashInfer** (and FA2/FA3 papers / upstream code the
authors cite). Ask:

| Question | What to check |
|---|---|
| **Parallelism dimensions** | Which axes are parallel (batch, head, sequence/Q tiles, KV tiles)? Same as FA/FlashInfer or a deliberate XPU mapping? Wrong axis → poor locality or races. |
| **Tile / block split** | Br, Bc (Q/KV tile sizes), how K/V are blocked, online softmax block schedule. Do tile shapes match XPU subgroup/SLM limits? Arbitrary tiles that fight the FA schedule need justification. |
| **Math equivalence** | Online softmax / rescale, causal & window masks, softcap, FP8/BF16 accumulate dtype, LSE merge (`merge_state`), sink tokens, MLA latent dims. Output and LSE should match FA/FlashInfer within tol — silent formula drift is a **BLOCK**. |
| **Paged / varlen layout** | page_size, indptr vs page table, ragged Q — same contract sglang `XPUAttentionBackend` expects (`flash_attn_with_kvcache`, `flash_attn_varlen_func`, `flash_mla_decode`). |
| **Numerical path** | Where is scale applied; is causal mask inside the gemm or after; any reassociation that breaks FA’s online softmax invariant. |

If the PR is **not** attention-like (gemm, moe, norm, quant), skip §5 or only
compare to the CUDA sibling kernel in sgl-kernel / sgl-kernel-xpu history.

### 6. Tests & Tolerances (`[TEST]`, **update UT if not**)
- Existing UTs should exercise the new/changed code path (shapes, dtypes,
  causal/page modes, edge cases the diff touches).
- If current tests **cannot** cover the change (new op, new tile path, new
  numeric mode) → author must **add/update unit tests** in the same PR.
- Existing UTs suffice if they exercise the diff; manual testing alone does not
  replace missing coverage.
- **Reference independence**: golden reference must be independent (plain PyTorch
  FP32/FP64 or FA/FlashInfer), not same-source kernel self-comparison.
- **Tolerances**: reuse the file's existing precision table (`precision[dtype]`)
  or justify any new/looser bound with measured max-abs error and numerical
  derivation. Require exact comparison for integer, index, routing, and layout
  outputs; pair aggregate error metrics with a max-abs bound.
- **Registration**: new test files must be registered in `tests/run_suite.py`.
- **Graph capture test**: ops claiming graph-capture safety or whose grid/kernel
  selection depends on shapes should include an `XPUGraph` capture+replay test.

## Light extra checks & output additions

- Public C++/Python op schema change → note sglang pin bump needed
  (`python/pyproject_xpu.toml` in sglang).
- Obvious correctness bugs (OOB, wrong stride, missing fence) still **BLOCK**.
- Do not demand sglang-tree CI green from this repo alone.
- **Multi-round reviews**: on round 2+, include a brief `Prior Findings Status`
  list (Fixed / Partially fixed / Declined / New) before new findings.
- **Understanding probes**: for complex hunks (index math, sync, asymmetric
  host/device bounds, dispatch heuristics), add 1–3 concise `Questions for the
  author` in the English draft when helpful.

Keep the report focused on the checks above and actual CI evidence. Follow the
common bilingual brevity and maintainer verdict rules in [SKILL.md](../SKILL.md).
