---
name: sglang-safe-rebase
description: "Resolve SGLang PR merge conflicts or select a green main base without pulling in unrelated main CI failures. Analyzes main CI health, exact merge-tree conflicts, and semantic drift, then presents concrete options and asks the user for explicit confirmation before rebasing, committing, pushing, or commenting. Run with /sglang-safe-rebase <PR number>."
---

# SGLang Safe Rebase & Conflict Resolution

Resolve PR merge conflicts or update a PR's base on `sgl-project/sglang` **without blindly rebasing onto a red `main` HEAD**.

## Core SGLang CI invariant

Core SGLang PR gates — `.github/workflows/pr-test.yml` (Base) and `.github/workflows/pr-test-xpu.yml` (XPU) — run on `pull_request_target` and explicitly check out **`github.event.pull_request.head.sha`** (the PR branch HEAD itself, **not** GitHub's synthetic `refs/pull/<N>/merge`).

- Keeping an older green base or rebasing onto a recent green `main` commit isolates `PR Test Base` and `PR Test (XPU)` from regressions landed on `main` afterward.
- Workflows on `pull_request` (e.g., `pr-test-amd.yml`, `pr-test-npu.yml`) still test the synthetic merge commit with current `main`.
- **Semantic drift caveat**: Because `PR Test Base` / `XPU` do not run against `main` HEAD, a clean git merge does not test runtime interactions with commits in `<pr_base>..main`. Always check for behavioral overlap in touched modules.

## Mandatory confirmation gate (NEVER skip)

**Always analyze first, present a recommendation, and ask the user for explicit confirmation before performing ANY write operation** (`git rebase`, `git commit`, `git push`, `gh pr comment`).

Even if the user invokes `/sglang-safe-rebase <PR>`, stop after producing the assessment and options unless the user has already explicitly approved a specific option in the same turn.

## Step 1: Gather PR, conflict, and `main` CI evidence (read-only)

1. **Inspect PR metadata & mergeability**:
   ```bash
   gh pr view <PR> --repo sgl-project/sglang \
     --json number,title,state,headRefOid,headRefName,baseRefName,mergeable,mergeStateStatus,author,headRepository,headRepositoryOwner,maintainerCanModify
   ```
2. **Fetch PR head and upstream `main` into temporary refs** (never touch the user's active branch or working tree):
   ```bash
   git fetch https://github.com/<headOwner>/<headRepo>.git <headRefName>:tmp/pr<PR>
   git fetch https://github.com/sgl-project/sglang.git main:tmp/upstream-main
   BASE=$(git merge-base tmp/upstream-main tmp/pr<PR>)
   ```
3. **Locate exact conflicts without modifying the worktree**:
   ```bash
   git merge-tree "$BASE" tmp/upstream-main tmp/pr<PR>
   ```
   - Classify each conflicting file:
     - **Positional / syntactic overlap** (e.g., adjacent lines, imports, decorator vs new sibling test method): strong candidate for **Option A (no-rebase conflict avoidance)**.
     - **Substantive / structural conflict** (same logic rewritten on both sides, API signature changed on `main`): requires **Option B (rebase onto green commit)** or **Option C (rebase onto `main` HEAD)**.
   - Also list non-conflicting files touched by both `$BASE..tmp/upstream-main` and `$BASE..tmp/pr<PR>` and flag any **semantic drift** (e.g., default flag flips, changed contracts in the same module).
4. **Check `main` CI health & recent green base candidates**:
   ```bash
   gh run list --repo sgl-project/sglang --workflow pr-test.yml --branch main --limit 5 \
     --json databaseId,conclusion,status,createdAt,headSha,displayTitle
   gh run list --repo sgl-project/sglang --workflow pr-test.yml --status success --limit 10 \
     --json databaseId,headSha,headBranch,createdAt,displayTitle
   ```
   - Check whether current `main` HEAD has known failures in `pr-test.yml` (especially `base-a-test-cpu` or `base-a/b/c` GPU stages).
   - If the PR is currently failing CI because of a `main` regression already fixed in a specific commit `<fix_sha>` (between `$BASE` and `main`), identify that commit and check whether `<fix_sha>` is green and `MERGEABLE` against `main` HEAD.
5. **Clean up temporary refs** if stopping before execution, or keep them only during the active session and always remove them before finishing.

## Step 2: Present assessment and ask the user to choose

Output a concise report (in Chinese by default, matching the user's language) with:

1. **当前状态**：PR head SHA、当前 base SHA、`mergeable` 状态、与 `main` 的距离（ahead/behind）。
2. **`main` CI 健康度**：最新 `main` 是否绿、有哪些已知红 job；最近的可用绿基线 SHA（如有）。
3. **冲突分析**：精确到文件和行号范围，区分纯位置冲突 vs 实质逻辑冲突，并标出同模块语义漂移风险。
4. **候选方案与推荐意见**（明确给出推荐项，并**征求用户决定要不要最终 rebase**）：
   - **方案 A（推荐当冲突为纯位置重叠且当前 base 已绿）：不 rebase，直接在 PR 分支上最小改动避开冲突**
     - 优点：不引入 `main` 新 fail；fast-forward push，不改历史。
     - 局限：仅适用于等价改写即可消除 `git merge-tree` 冲突的情况。
   - **方案 B（推荐当需要引入某个 `main` 修复或必须 rebase，但 `main` HEAD 发红）：rebase 到指定较近的全绿 commit `<green_sha>`**
     - 提前说明该 `<green_sha>` 相对 `main` HEAD 是否仍 `MERGEABLE`、会带上哪些关键 commit、以及与 `main` HEAD 之间有无语义漂移。
   - **方案 C（推荐当 `main` HEAD 本身全绿，或存在必须对齐最新 `main` 的实质冲突）：直接 rebase 到最新 `main` HEAD**
   - **方案 D：暂不修改分支**（等待 `main` 修复或交由作者处理）。

End Step 2 by explicitly asking the user:
- 是否执行推荐方案（或选择其他方案）？
- 执行后是否需要 push 到 PR 分支，以及是否需要在 PR 下发布说明 comment？

## Step 3: Execute only after explicit user confirmation

1. **Always work in an isolated temporary worktree**:
   ```bash
   git worktree add --detach /tmp/pr<PR>-safe-rebase tmp/pr<PR>
   ```
   Never run `git checkout`, `git rebase`, or edits in the user's main workspace.
2. **Apply the approved option**:
   - **Option A (no rebase)**:
     - Make the minimal behavior-preserving edit on top of `tmp/pr<PR>`.
     - Commit with a clear message (e.g., `[Fix] <scope>: Avoid merge conflict with main in <file>`).
     - Verify zero conflicts against `tmp/upstream-main` via `git merge-tree "$BASE" tmp/upstream-main HEAD`.
   - **Option B / C (rebase)**:
     - `git rebase <target_sha>` inside the temporary worktree and resolve conflicts cleanly.
     - Verify zero conflicts against `tmp/upstream-main` via `git merge-tree "$(git merge-base tmp/upstream-main HEAD)" tmp/upstream-main HEAD`.
3. **Push (only if confirmed)**:
   - Option A: fast-forward push (`git push https://github.com/<headOwner>/<headRepo>.git HEAD:refs/heads/<headRefName>`).
   - Option B / C: force-with-lease (`git push --force-with-lease=...` checking the expected old head SHA so no concurrent author push is overwritten).
   - Check `maintainerCanModify` first; if `false`, report that push is not permitted and provide the patch/commands for the author instead.
4. **Verify on GitHub & optionally post PR comment**:
   - Re-check `gh pr view <PR> --repo sgl-project/sglang --json headRefOid,mergeable,mergeStateStatus` to confirm `MERGEABLE`.
   - If the user requested a PR comment, post a concise English comment stating:
     - Exact commit SHA and file-level change made;
     - Whether the branch was rebased or kept on `<base_sha>` (and why: avoiding unrelated `main` CI failures);
     - Verification (`git merge-tree` zero conflicts + GitHub `MERGEABLE`).
5. **Always clean up**:
   ```bash
   git worktree remove /tmp/pr<PR>-safe-rebase
   git branch -D tmp/pr<PR> tmp/upstream-main
   ```
