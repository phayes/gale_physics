---
name: add-functions
description: Add WESL functions to new or existing modules of the Gale physics library, including requested roadmap items. Coordinate the latest Astra workers in separate worktrees, review each commit with Claude Fable, and integrate approved work locally.
---

# Add functions to Gale

Act as coordinator. Workers design and implement one module each. You review
and integrate their commits. Never push. Paths below are relative to the Gale
repository root.

## Plan independent assignments

Read `AGENTS.md` and `docs/contributing/index.md` first. Consult the
[design proposal](https://github.com/phayes/nibe/blob/master/docs/dev/roadmap_gale_physics.md)
for plans. Check the source for current behavior. Ask what to add if
the user supplied neither a target nor a request to choose from the proposal.

A function that is useful without physics belongs in Nibe. Report it to the
user as a candidate for Nibe and leave it out of the assignments.

Record the integration branch, starting commit and existing local changes.
Group related functions in the same module under one owner. Check for shared
test files, new helpers and dependencies across assignments. Explain overlaps
and ask the user how to sequence dependent work before launching the affected
workers. Continue with independent assignments.

## Launch Astra workers

Use a fresh, user-visible Codex Desktop chat per assignment so the user can
steer each worker directly. Use the latest available Astra model listed by
`create_thread`, passing its exact model ID explicitly. Keep at most two
workers active while Gale is being bootstrapped. Fill slots as workers finish.

- Check authorization for opening and messaging worker chats and sharing
  module diffs and relevant guide excerpts with Claude Fable for review.
  Ask together for any missing permissions.
  If the required tools or models are unavailable, report the blocker.
  Do not silently substitute a different model or a background worker.
- Use `list_projects` to match the checkout. Call `create_thread` with a
  short title, the project ID, a `worktree` environment starting from the
  integration branch, and the brief below. Track each thread ID, model,
  worktree, branch, base and tip. Use `wait_threads` and `read_thread` for
  progress and `send_message_to_thread` for follow-ups in the same chat
  with the same model.
- Respect direct user steering. Check the latest report and commit before
  acting, especially if the assignment changed or the report was truncated.

### Worker brief

Supply the requested topic, functions, source of the request, existing module
if specified, and other assignments to avoid. If the main checkout has a
`.cargo/config.toml` that patches Nibe, include its contents: git ignores the
file, so a new worktree does not have it. Include these instructions in
each fresh chat.

> Implement just this assignment in your own Gale worktree. You are the
> worker. Do not launch more workers, merge or push. Verify your checkout
> and use a unique `codex/` branch if detached.
>
> Read `AGENTS.md`, the contributor guide and the Nibe contract, style and
> testing guides it links to. Search Gale and Nibe first for existing
> operations and conventions. Choose names, types, contract and any new
> module path. Stop and report if you need a general-purpose helper that
> Nibe lacks.
>
> Write the first version from Gale, Nibe and your own knowledge. Defer web
> searches and other implementations until the coordinator requests the
> prior-art pass. For a user-requested port of a specific implementation,
> check its license and preserve required notices from the start.
>
> Edit only your module `shaders/<path>.wesl`, its tests beside it and its
> consumer shader `tests/shaders/<module>.wesl`, which must call every
> public function in the module.
> You may ask the coordinator to expand your assignment, including a move
> to another module, changes to an existing public API or contract, or edits
> to shared files, Rust or docs. Describe the change, why it helps, which
> files it affects and any impact on other workers. Wait for explicit
> approval before making that change. Continue independent work in scope.
>
> Document the contract and test each specialization against independent
> expected values. Exercise the boundaries. Preserve existing coverage and
> follow `AGENTS.md` for tests that pass by construction. Stop
> and report bugs in Gale, Nibe, the toolchain or platform without working
> around them or weakening a test.
>
> Run only `niffer check`, `cargo test --locked`, then filtered
> `niffer test`. Cover every
> new or changed test file and, for an existing module, all its existing test
> files too. Search test imports across Gale, including direct consumers
> outside the module directory. Filters match test paths by
> substring, such as `niffer test dynamics::spring`. Add filters for other
> test paths. Verify the tests actually ran. Report skips, zero matches and
> missing GPU execution separately. On Apple Silicon, follow the intermittent
> Metal failure guidance in Nibe's `docs/known_issues.md` and report both runs.
>
> Inspect the diff and commit only your assignment in one commit. Follow
> applicable attribution instructions. Amend that commit for revisions.
> Confirm the tested tree matches the commit and the worktree is clean.
> Report the hash first, then the branch, worktree, module path, new or
> existing status, public functions, exact commands and results, GPU adapter
> and backend, blockers and uncertainties.

On Apple Silicon, stagger GPU runs to avoid concurrent Metal tests.

### Requests to expand an assignment

Relay every request and its rationale to the user. Check for conflicts with
other assignments and ask Claude Fable for an independent decision on the
specific proposal via `$claude-subagent` with `--purpose review --mode context`.

If you and Fable both explicitly approve the same scope, tell the user what
you approved and let the worker proceed without waiting for a reply.
Otherwise, including when Fable is unavailable, ask the user to decide and
keep the proposed change on hold. Respect any limits the user has set.
Send the decision to the worker, update affected assignments before edits
begin and review the resulting diff as usual.

## Review each commit as it arrives

1. At the first hash, ask the worker to research prior art while you review.
   Request ideas for algorithms, edge cases, contracts and tests. Reusing an
   algorithm is fine; transliterating code is not. Sources and licenses need
   not be recorded. No editing during this pass.
2. Read `git show <hash>` yourself, including tests. Derive the physics and
   the expected test values independently.
   Verify scope and a single commit over the recorded worker base. Recover
   missing evidence from the worker. Bind test results and reviews to that
   exact hash and parent. Restart review if the worker amends it.
3. Use `$claude-subagent` with `--purpose review --mode context` for Claude
   Fable. Supply the assignment, hash, parent, complete diff from Git,
   relevant guide excerpts and test evidence. Request findings by file and
   line for that revision. Confirm the model and a complete review before
   approval. Report a blocked review and hold that module if it cannot run.
   When available, also ask an independent read-only Codex reviewer for a
   second pass with the hash and worktree. Keep reviewers out of the edits.
4. Check scope, names, placement, rendered comments, contract boundaries,
   failure cases and execution requirements. Check every specialization is
   called. Reject tests that compare a wrapper to its delegate, repeat GPU
   guarantees or derive expectations from the result. Verify existing APIs,
   contracts and tests stayed intact except for agreed changes.
5. Verify findings against the code. Combine them with useful prior art and
   send one set of changes to the same worker. Have it rerun its checks,
   amend and report the new hash. Inspect `git diff <old> <new>` and repeat
   review on the revised commit, including Fable. Aim for two rounds. If
   fixes stop converging, summarize open findings and ask how to proceed.

## Integrate and verify

Serialize integration as modules clear review. Keep other reviews moving.
Have the worker rebase onto the current integration tip, resolve conflicts,
rerun its checks and report the new hash. Compare the approved and rebased
patches yourself with `git range-diff <old>^! <new>^!`. Repeat review,
including Fable, for changed patches or changes in behavior from the new
base. Confirm the tested hash is the worker tip and its sole parent is the
current integration HEAD. Run `git merge --ff-only <approved-hash>` in the
main checkout. If the base advanced, repeat the rebase and verification.
Protect unrelated changes.

After all workers finish, perform one integration pass.

1. Run every check in “Check your change” in `docs/contributing/index.md`,
   including `niffer check` and unfiltered `niffer test`.
2. Compare the additions with one another, the rest of Gale and Nibe.
   Consolidate duplicate operations and helpers. After fixes, inspect
   the diff and repeat the full checks.
3. Commit any integration changes separately from the module commits.

Report what landed for each new or extended module, including its path,
functions, worker model, reviewers, adapter and backend. Include check
results and omissions, deduplication changes, unresolved bugs, unmerged
work and reasons, remaining worktrees, commits on the integration branch
and confirmation that nothing was pushed.
