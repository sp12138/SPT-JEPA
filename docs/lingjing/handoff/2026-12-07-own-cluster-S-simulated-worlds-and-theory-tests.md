# Plan for session S: the simulated worlds and the theory tests of all variants, on the project's own cluster

Written 2026-12-07 by the design side. Status: approved by the project lead on
2026-12-07. Session S is a new session on the project's own cluster
(the one on which this repository's main checkout lives). Read
`2026-12-07-shared-sessions-00-coordination.md` ("the coordination document")
for who does what, then this plan, then the common document
(`2026-12-06-arms-00-common-foundation-and-test-bench.md`), and the three
variant documents when you reach their tests. Where this plan and those
documents differ on order or scope, this plan holds. All paths are relative to
`~/code/SPT-JEPA`.

## 1. What this stream pursues

**Goal.** Small simulated worlds in which the right answer is known, and on
them the predictions the theory makes for each variant of the objective.
Example: six on-off switches that flip with probability 0.5, 0.40, 0.30, 0.20,
0.10 and 0.02 in every frame; the theory says how many of them each variant
keeps at each weight on the KL (5, 4, 3, 2, 1 at weights 1.02, 1.1, 1.25, 1.75
and 4 for the exact rule). These tests justify the theory in the paper.

By the project lead's decision of 2026-12-07 they are nice to have: "if they
fail, we can skip them". A test that fails within its effort limit is reported
in full and left. Nothing on the shared machines waits for this session.

**Measure.** For each variant the highest gate passed on the simulated worlds
(common document, Section 10: Gate U, V, L, P), and the scenario table (common
document, Section 5.4) as far as it is filled.

**Status.** Nothing has been run.

## 2. Decided for this stream (closed)

- Everything in Section 2 of the common document and of the coordination
  document.
- 2026-11-26, the project lead: "Designing of a toy example and evaluation are
  so essential"; the earlier methods failed in part because their components
  were never tested where the answer is known.
- 2026-12-07: the weight beta is "a hyper-parameter to tune"; the value 1 is not
  an argument the experiments have to verify.
- 2026-12-07: the correction for a data-collection policy that reacts to noise
  stays in the theory, with one optional simulated test (the world
  `collector`).
- Agreed with the evaluation line on 2026-12-07: on this cluster the method
  line submits no GPU job on the main partition. This session runs on the CPU
  partition.

## 3. Still open

Whether a run on the image world may use one GPU of the preemptible partition
(`lowprio`, with requeue) when it takes more than an hour on CPUs. Default:
no; report the timing and ask.

## 4. What changes against the common document

1. You carry Part 0a to Part 0d of the common document (workspace and
   launcher, the two simulated worlds, models and losses, controls and
   reference rows) and then, in place of three separate sessions, the
   simulated parts of all three variant documents (their Parts A to D). You do
   not build the PushT harness (Part 0e) or anything of Part 0f: the
   benchmarks run on the shared machines, in sessions A and B.
2. The scheduler rules of the common document, Section 4, and the launcher of
   Part 0a apply as written, with CPU jobs only: `--account=k2m
   --partition=cpuonly --qos=cpuonly`, at most 96 cores at a time. Nothing but
   editing, light inspection and job submission on a login node.
3. Records: claim the frontier direction `arms-test-bench` and record there,
   as the common document's Section 12 says. Gate reports of a variant are
   also logged under that variant's direction (`arm-gaussian`,
   `arm-contrastive`, `arm-forecast-decoder`) as findings.
4. Sessions A and B write their own loss code on the shared disk; you share no
   code with them. Both sides implement the formulas of the same documents and
   pass the same unit checks.

## 5. The work, in order

Work in the worktree and on the branch that step 1 of the common document's
Part 0 names (`.tmp/wt-arms-bench`, branch `lingjing/arms-bench`). Write your
own predictions on each card before launching; the design side's predictions
in the documents are to be tested, not trusted.

**Part S1. Workspace, worlds, models, controls (common document, Part 0a to 0d).**

1. Steps 1 to 3 (workspace, environment, launcher, CPU only).
2. Steps 4 to 6 (the worlds `vec` and `pix`, their world cards with the three
   rows of the ladder table, the threshold of the reconstruction model and the
   ranges of the weight on which each variant is right; the presets `core`,
   `ladder`, `rich`, `small`, `dotgrid`).
3. Steps 7 to 10 (encoders, predictor, decoder, the rate and the scale term,
   the three information terms, the baselines' losses, training and
   evaluation, tests).
4. Steps 11 and 12 (controls and reference rows; README; tag
   `bench-v1-synthetic`).

   Done when: the controls of the common document's Section 8.2 pass, the
   reference tables exist, and the tag is set.

**Part S2. The variance-based variant (its document, Parts A to D).** First,
because it has no cap and its terms are closed forms. Which values of the
weight beta train, on a grid from 0.1 to 10, with each of the two things the
predictor can read, and on which of them the dot is dropped while the true
state is kept; the same content at sizes 8, 16 and 32 with one value of beta
(Gate V); the ladder of switches against its two rows (Gate L); pixels (Gate
P); its scenarios. Optional, as a check of a calculation for the theory
session and not a requirement: a finer grid of beta around the value at which
the dot leaves, beside the calculated curve. Also step 6a of that document:
the variance floor of the content-and-geometry paper changed in four steps, to
see at which step the dot leaves.

**Part S3. The contrastive variant (its document, Parts A to D).** The same
first question; how many frames the estimate compares; Gate V, Gate L, Gate P;
the world `rich`, where it is predicted to keep about 6, 8 and 10 of 16
switches at 256, 1,024 and 4,096 compared frames; and step 6a of that
document, the categorical form.

**Part S4. The generative variant and the reconstruction model beside it (its
document, Parts A to C).** Whether the dot is dropped across the grid of beta
(Gate V, Gate P); the ladder; the map over the dot's size and its number of places
with the predicted threshold of the reconstruction model (step 9); the world
`small`, where no weight is predicted to be right for the reconstruction model
(step 9a).

**Part S5. The scenario table.** Common document, Section 5.4: one row per
prediction, with what was predicted and what each variant did. Predicted
failures that appear are evidence for the paper's part on the variants;
predicted failures that do not appear are reported as they are.

Parts S2 to S4 may run side by side once Part S1 is done.

**Gates and effort limits.** Common document, Section 10. Gate U of each
variant (its unit checks) is required before any training with its loss. Each
of Gates V, L and P is closed when it is not passed after its planned cards
and four more from the variant's search programme (Section 7 of its
document): write what failed, the measurements and the diagnosis so far, and
go on.

**Backlog.** The world `jitter` (a frame that does not determine the true
state); the optional world `collector` with its one weighted run (common
document, Section 8.1; agree its design with the theory session through the
frontier log first); more seeds behind any reported gate.

## 6. Limits

CPU jobs only, at most 96 cores at a time. No GPU job (Section 3). No pushing:
commit each verified step locally. Needs the project lead's approval: any GPU
job, any download, starting another session, pushing a branch.

## 7. What to report

One report per part, in the report form of the communication guide, with the
direction's record and the experiment items of `frontier/MANUSCRIPT.md`
brought up to date first: the table of readers' scores per quantity, through
the noise and without; the noise score and the true-state score; usage; the
predicted numbers beside the measured ones. A result that bears on a statement
of the theory (a dot that stays readable at the largest weights with a trained
predictor; a ladder that deviates from its card; the curve at a weight of 1)
is written as a `handoff` entry for the direction `identification-theory`.

## 8. Risks and responses

- *A reader misses content that is there.* The positive control (a
  reconstruction model at a small weight holds the dot) must pass on a world
  before that world's results count. If it fails, enlarge the reader, not the
  threshold.
- *No value of beta both trains and drops the dot on the simplest world.* Work
  through the search programme of the variant's document; when the gate's
  limit is reached, close it and report with the scores across the grid: this
  is the main risk of the two variants without a decoder, and the sessions on
  the benchmarks need to hear of it early.
- *A prediction of the theory fails.* Report it as it is, with the run; look
  for the cause in the implementation and the estimate first; do not tune the
  world until it agrees.

## 9. Starter prompt

> Carry out
> `docs/lingjing/handoff/2026-12-07-own-cluster-S-simulated-worlds-and-theory-tests.md`
> in `~/code/SPT-JEPA` (read it on the main checkout, with the documents it
> names). The decisions in the "decided" sections are settled. Claim the
> frontier direction `arms-test-bench`, work in the worktree and on the branch
> the plan names, and take the parts in order: S1, then S2 to S4 side by side,
> then S5. CPU jobs only, through the scheduler; no GPU job, no download, no
> push. A gate that is not passed within its effort limit is closed and
> reported, and the work goes on. Ask the project lead only about the open
> item of Section 3 or before crossing a limit. Write each card's predictions
> before launching, commit each verified step locally, and report after each
> part as Section 7 says.
