---
name: add-functions
description: Add functions to the Gale physics shader library, as new modules or as additions to existing modules. A coordinator assigns each worker one module (new or existing) in its own worktree, has each commit reviewed by a separate Opus agent and by Codex, merges the approved work, then runs the full checks and a deduplication sweep. Use when asked to add one or more new library modules, to add new functions to an existing module, or to work through module items on the roadmap.
---

# Adding functions to the library

You are the coordinator. You assign work, review it, and integrate it. Workers
design and write the functions, in new modules or in existing ones. Never
push.

**Arguments:** a list of modules or functions to add, or a request to pick some
from the [design proposal](https://github.com/phayes/nibe/blob/master/docs/dev/roadmap_gale_physics.md)
(`../nibe/docs/dev/roadmap_gale_physics.md` in side-by-side checkouts). If
neither is given, ask.

**Without workers:** the user may ask you to write the functions yourself. Then
skip the worker steps, commit each module separately, and put every commit
through [step 3](#3-review-each-commit), including the prior-art pass, which
you do yourself after the first version is committed.

## 1. Assign

Split the request into leaf assignments. An assignment is a small number of
related functions in one module: either a new module, or additions to one
existing module.

Check what belongs where first. A function that is useful without physics
belongs in Nibe, not Gale. Report those to the user as candidates for Nibe's
own `add-functions` skill, and leave them out of the assignments.

Assignments in one run must not depend on each other (including by needing
the same new helper), and no two may share a module. If the request has such a
dependency, tell the user which modules are involved and why, and ask before
spawning anything affected.

Run at most **2** workers at a time while Gale is being bootstrapped. Queue the
rest and start one as each slot frees.

Give each worker only the topic, the functions wanted, and the source of the
request (the roadmap entry, or the user's words). If the user explicitly asked
for a port of a specific implementation, say so in the assignment: the worker
may use that source from the start, after checking its licence and preserving
its notices.

## 2. Spawn workers

Start each worker as a full session of its own, in its own worktree, that the
user can open, watch, and talk to directly. Do not use subagents (the Agent
tool) for workers. In the Claude desktop app, that is
`mcp__ccd_session__start_session` with `initiation: "user_asked"`,
`context: "fresh"`, and `use_worktree: true`, one call per worker, with a
short `name` taken from the assignment. If no tool for starting sessions is
available, stop and tell the user.

Choose each worker's model from the complexity and difficulty of its
assignment, and always pass it as `model`. A worker started without one
inherits your model, which can be far more expensive than the work needs.

- **Opus** for fairly straightforward work: known formulas, small value-level
  functions, additions that follow an existing pattern in the module.
- **Fable** for more difficult work: solvers, constraint formulations, subtle
  numerical or synchronization contracts.

A worker cannot use a more capable model than yours. If an assignment calls
for Fable and you are running on a lesser model, tell the user before
starting it. Tell the user which model each worker runs on.

The user may steer a worker themself. Treat a worker's latest commit and
report as the truth, even where they differ from the assignment you gave.

Use this brief, filling in the assignment. If the main checkout has a
`.cargo/config.toml` that patches Nibe, paste its contents into the brief: git
ignores the file, so a new worktree does not have it.

> You are adding functions to Gale, a GPU physics library, working alone in
> your own worktree. They go in one module: a new one, or the existing one your
> assignment names. Read `AGENTS.md` and `docs/contributing/index.md` first.
>
> **Assignment:** <topic, functions wanted, source of the request, and the
> existing module if the functions extend one>
>
> **Local Nibe patch:** <none, or the contents to put in `.cargo/config.toml`>
>
> Other work happening right now, which you must stay clear of:
> <the other workers' assignments>
>
> You decide the function names, supported types, and the contract, and for a
> new module its path. Search Gale and Nibe first, so you do not duplicate
> something that already exists and so your names fit their neighbours. If you
> need a general-purpose helper that Nibe lacks, stop and report it.
>
> **Do not look up other implementations.** Write the first version from the
> contributor guides, Gale, Nibe, and your own knowledge. No web
> search, no reading other libraries' source. This keeps the licensing clean.
> You will be asked to look at prior art later.
>
> **Files you may change:** your module `shaders/<path>.wesl`, its tests beside
> it, and its consumer shader `tests/shaders/<module>.wesl`, which must call
> every public function in the module.
> You may ask the coordinator to expand your assignment, including a move
> to another module, changes to an existing public API or contract, or edits
> to shared files, Rust or docs. Describe the change, why it helps, which
> files it affects and any impact on other workers. Wait for explicit
> approval before making that change. Continue independent work in scope.
>
> **Checks:** run `niffer check`, then `cargo test --locked`, then
> `niffer test` filtered to your module, for example
> `niffer test dynamics::spring`. Run only those. Do not run the whole GPU
> suite or the other contributor checks. Skipped tests are not passes; report
> them as such.
>
> If you hit a bug in Gale, Nibe, the toolchain, or the platform, stop and
> report it. Do not work around it.
>
> When the work is done, commit it in your worktree as a single commit whose
> message ends with the attribution line; amend that commit for later
> changes. Finish with a report.
> Put the commit hash on the first line, because the coordinator sees only the
> start of your message. Then give the module path, whether the module is new
> or existing, and the public functions you added, the exact test
> commands you ran with their results and the adapter and backend they ran on,
> anything you could not do, and anything you are unsure of.

### Requests to expand an assignment

Relay every request and its rationale to the user. Check for conflicts with
other assignments and ask a read-only Codex agent for an independent
decision on the specific proposal.

If you and Codex both explicitly approve the same scope, tell the user what
you approved and let the worker proceed without waiting for a reply.
Otherwise, including when Codex is unavailable, ask the user to decide and
keep the proposed change on hold. Respect any limits the user has set.
Send the decision to the worker's session with `SendMessage`, update affected
assignments before edits begin and review the resulting diff as usual.

## 3. Review each commit

Handle each worker as it reports. A worker's report reaches you as a short note
that may be cut off, so rely on the commit itself, and ask the worker for
anything the note leaves out.

**Start the prior-art pass.** As soon as a worker reports its hash, send it
this with SendMessage, so it works while you review:

> Your commit is under review. Now look up how other implementations handle
> these functions, and note any ideas that would improve yours: better
> algorithms, edge cases you missed, sharper contracts, more useful tests. Use
> what you find for ideas only. Do not copy code, and do not edit anything yet.
> Report the ideas with their sources and each source's licence.

**Review.** Three independent reviews cover each commit:

1. **You.** Read the commit (`git show <hash>`), including the tests.
2. **A separate Opus reviewer.** Start a fresh subagent with the Agent tool,
   `subagent_type: "general-purpose"` and `model: "opus"`. Never use a fork,
   which would share your context and your opinions. Give it the brief below.
3. **Codex.** Give a read-only Codex agent the same brief. If Codex is
   unavailable, say so in the final report.

Do not use the `advisor` tool for these reviews. Do not tell either reviewer
what you or the other one found.

> Review one commit of Gale, a GPU physics library written in WESL. Work
> read-only: do not edit files or change git state.
>
> **Commit:** <hash> in <worktree path>
> **Assignment:** <the assignment the author was given>
>
> Read `AGENTS.md`, `docs/contributing/index.md` and the Nibe guides it links
> to, then `git show <hash>`. Check claims against the source, including any
> Nibe functions the code calls. Derive the formulas and the expected test values
> yourself. Look for: <the list below>
>
> Report findings ordered by severity. For each, give the file and line, a
> concrete input that shows the problem, and a suggested fix. Separate
> confirmed defects from suggestions. If you find none, say what you checked.

Review for:

- A contract that states the domain, units, result, and failure cases, and an
  implementation that keeps it at the boundaries.
- Physics that is right: signs, units, behavior as `dt` goes to zero or grows
  large, and no energy gained by accident.
- Tests that can fail (see `AGENTS.md`), cover every specialization, and check
  against independent expected values.
- Names, module placement, and comments that fit Gale, Nibe and the style guide.
- General-purpose functions that belong in Nibe.
- In an existing module: public functions and contracts that were already
  there are unchanged (unless you agreed otherwise), and its existing tests
  still run, pass, and were not weakened.
- Changes outside the files the worker was allowed to touch.
- Any other notable issues discovered.

**Send findings back.** Check each finding against the code yourself. Combine
your findings, the Opus reviewer's, Codex's, and the prior-art ideas worth
adopting, and send them to the same worker with SendMessage. It makes the
changes, reruns its checks, amends its commit, and reports the new hash. Review
the new commit the same way (`git diff <old> <new>` shows what changed), with
both reviewers. You may continue the same reviewers for later rounds.

Aim to approve within two rounds. A further round is fine when it is
warranted, such as a narrow fix that is clearly converging. If the work is not
converging, tell the user what is stuck and the outstanding findings, and ask
how to proceed.

## 4. Merge

As soon as a worker's work is fully approved, tell it to rebase its commit
onto the current branch, resolve any conflicts, rerun its checks, and report
the new hash. If the rebase changed more than context, review the result.
Then, in the main working directory, run `git merge --ff-only <worker
branch>`; if that fails because another module landed first, have the worker
rebase again. Do not wait for the other workers.

## 5. After everyone is done

Do this once, after every worker has finished and all approved work is merged.

1. Run every check in "Check your change" in `docs/contributing/index.md`,
   including the full `niffer test`.
2. **Deduplication sweep.** Compare the new and changed modules with each
   other, with the rest of Gale, and with Nibe. Look for functions that do the
   same thing under different names and helpers repeated across modules. Fix
   what you find, then rerun step 1.
3. Commit the results on the current branch, separately from the module
   commits.

## 6. Report

Tell the user, per module: whether it landed, its path, whether it is new or
existing, the public functions added,
who reviewed it (the Opus reviewer, Codex, or both), and the adapter and backend
its tests ran on. Then list the checks run in step 5 with their results, what
the deduplication sweep changed, functions that belong in Nibe, modules that did
not land and why, bugs workers stopped on, and worktrees left in place. List the
commits made on the current branch, and say that nothing was pushed.
