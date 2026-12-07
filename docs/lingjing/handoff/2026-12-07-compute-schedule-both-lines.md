# Compute schedule for both lines, from 9 December to mid-January

Written 2026-12-07 by the design side. Status: APPROVED by the project lead
on 2026-12-07, both decisions of Section 6 included. Every number is an estimate from published
costs and step counts; the first timings on the machines replace it. An
identical copy is kept in SPT-JEPA at
`docs/lingjing/handoff/2026-12-07-compute-schedule-both-lines.md`; a change is
made to both.

Readers: sessions A and B (method line), session C (evaluation line), and the
sessions on the design side's own cluster. The GPU use rules are Section 6a of
the method line's coordination document and Section 4, item 4 of session C's
plan; this document adds item 8 to them and says what runs when and where.

## 1. Why GPUs would sit idle, and the remedy

The core of both lines is about 9,600 to 13,200 GPU-hours: the evaluation
core 7,000 to 9,000, the method line 2,600 to 4,200 (revised 2026-12-07: a
measured run of the content-and-geometry setup costs 2.4 GPU-hours, and the
second pillar gained the comparison arm on DreamerV3). The five shared machines
(40 H200) give about 5,700 GPU-hours a week at 85 percent use, so the core is
less than three weeks of them. GPUs go idle not for lack of total work but
because rows wait on other rows: a stage waits for the report on the stage
before it, a milestone for the one before it, every run for the first two days
of set-up.

Example. Session C's plan scores "policy with no robot step" and "plain
imitation" in stage B. Neither needs DROID or a robot-step run: they need the
released weights and the LIBERO demonstrations, which exist on the second day.
Under the stage order they start in the second week; under this schedule they
start on day 2 and fill GPUs that would otherwise wait for the DROID download.

Three rules follow, written as item 8 of the GPU use rules:

1. **A row starts when its inputs exist**, not when its stage or milestone
   starts. Its inputs are code that has passed its checks, data on the disk,
   the checkpoints it reads, and, for a row of a converted model, the setting
   chosen by its screen. A stage report is still written when the stage's last
   row is in.
2. **Three layers of work.** Layer 1: rows on the critical path (a later row or
   a decision waits on them). Layer 2: rows needed whatever the earlier results
   say (rows of published bases, further seeds of planned rows, full tests,
   rows of the approved core that no stage report can remove). Layer 3: the
   backlog of each plan. A free GPU takes, in order: its owner's layer 1, any
   session's portable layer 1, its owner's layer 2, any session's portable
   layer 2, layer 3.
3. **Whole packages, not single jobs, cross between clusters.** The shared
   machines and the design side's cluster share no disk, and the shared
   machines cannot push. A package that runs on the design side's cluster is a
   set of rows that needs no data from the shared disk and reports as one table
   (Section 5).

## 2. Parallel tracks inside each session

**Session C (evaluation).** Five tracks from day 1:

- Data: the 35-hour subset of DROID first, then the rest while stage B runs.
- Scoring: the released models on `TEST_CASES` as many short jobs at once,
  packed several to a GPU when one leaves it under half busy.
- Rows without a robot step (layer 1 of stage B), from day 2: policy with no
  robot step, plain imitation, policy on random weights, and the model trained
  on the demonstrations alone, for every family with its code and weights in.
- Robot steps: the four families at the same time, one machine each where a
  run needs eight GPUs. The timing run of stage A, step 7, is started with the
  settings of stage B and continues as the stage B run instead of being thrown
  away.
- Planning test of the predictor family (F1).

**Session B (method, planning family).** Two tracks:

- Code: `losses-v0` on day 1, the readers (`kit-v1`) on day 2.
- Rows of published methods (layer 2), from the moment B0 (c) reproduces: the
  variance floor alone and the paper's full method in all seeds on PushT, Cube
  and the medium maze (the base rows of B2 and B3), the same two rows at every
  size of the series (the base rows of B4), and the public JEPA baseline on
  OGBench Scene, Cube and PushT in five seeds (the base rows of B5). None of
  them needs the screen.
- Screens: every candidate of a round launched at once, one job per setting
  and seed; the next round starts when the last job of the round ends.

**Session A (method, Dreamer family; only once the project lead agrees to the
second pillar).** Two tracks:

- Bring-up with the resume wrapper, A0, and the cheap tests of A1.
- Rows of the unmodified bases (layer 2), from the moment A0 reproduces on
  Walker Walk: DreamerV3 and R2-Dreamer on all six tasks, in the three
  conditions, three seeds, at once, not three tasks first. Dreamer runs are
  limited by the simulator rather than the GPU; pack three or four to a GPU if
  A0's measurement shows one run leaves it mostly idle.

## 3. Week by week on the shared machines

Demand in GPU-hours, against about 5,700 a week available at 85 percent use.
"With the early start" means decision 1 of Section 6 is taken.

| Week | What runs | Busy share |
|---|---|---|
| 1, 9 to 15 Dec | C: stage A, rows without a robot step, 35-hour robot steps from about day 3 (about 2,100). A, B: set-up, rows of published methods (500 to 1,300) | about 55 to 70 percent; the set-up days cannot be filled |
| 2, 16 to 22 Dec | C: stage B finishes, report about 18 Dec; with the early start, the 350-hour runs begin on GPUs that would idle (about 3,000). A, B: screens, first headline rows (800 to 1,200) | about 80 to 90 percent |
| 3, 23 to 29 Dec | C: the rest of stage C (about 3,500). B: size series, reference table. A: headline on three tasks (800 to 1,500) | full; overflow to the design side's cluster |
| 4, 30 Dec to 5 Jan | C: stage C ends about 1 Jan, second tier begins. A: the other three tasks. B's GPUs go to the second tier | about 85 to 90 percent |
| 5, 6 to 12 Jan | second tier ends; the internet-video add-on if approved; the method line writes | depends on the add-on |

Expected ends: the core of both lines about 1 January, the second tier about 8
January. Without the early start, stage C begins only after its table, about
20 December, and ends about 5 January, with the second tier to about 12
January. The longest pole either way is the 350-hour robot-step run of the
most expensive family, which holds one machine for several days; it is the
first run of stage C to start.

## 4. What the gain is and is not

The calendar gain is modest, about four to seven days, because set-up and the
350-hour runs set the pace. The larger gain is that the GPU-hours freed in
weeks 2 to 5 go to layer 2 and 3 work that makes the results stronger: more
seeds where a difference is close, the full test instead of the subsample for
headline rows, and the remaining tasks of the second pillar.

## 5. The design side's own cluster

**What it can give, measured 7 Dec.** Its main partition is at the 48-GPU cap
of all the project lead's projects, with 42 jobs of another project waiting
and none of ours running; in the last seven days the main partition delivered
almost nothing (about 80 GPU-hours in total). The preemptible partition
(`lowprio`, no cap, jobs can be stopped and requeued) delivered between about
75 and 870 GPU-hours a day to the project lead's jobs, nearly all of them
another project's, which has about 610 jobs waiting there. So this cluster is
bonus capacity of uncertain size, and every GPU it gives these two lines is
taken from that other project unless the cluster has spare.

**Which runs go there.** Only packages that (a) need no DROID and nothing from
the shared disk, (b) resume after preemption, (c) are layer 2 or 3, so that a
slow week delays nothing on the critical path, and (d) report as one table:

| Package | What | Rough cost |
|---|---|---|
| E1 | the full LIBERO-Plus test for the released policies (pi0.5, Cosmos Policy, OpenVLA-OFT), a second-tier item | 300 to 500 |
| E2 | policies trained at each level of `DEMOS` on the released weights (the "no robot step" row of stage C), for F2, F3 and F4 | 300 to 600 |
| E3 | the RoboCasa365 test of the released models, a second-tier item | 300 to 600 |
| M1 | the size series rows of the two published methods in the content-and-geometry setup (B4's base rows), from the same tagged reproduction code | about 190 |

The variant rows of the method line stay on the shared machines: their loss
code lives there, and a second implementation would put two codes into one
table. Session S keeps its CPU work here as planned.

**Rules.** At most 16 `lowprio` GPUs at a time for both lines together (the
project lead may change the number). A package belongs to one cluster at a
time: until the design side tells session C that it took a package, C owns it;
when the design side gives one back, it says so in one message. Results come
back to the sessions as the package's table in a message; checkpoints do not
cross. If the cluster gives nothing in a week, the shared machines take the
packages in weeks 4 and 5, which moves the second tier's end by about two to
three days.

## 6. Decisions of the project lead (approved 2026-12-07)

1. **Early start of the 350-hour runs.** Session C's plan waits for the stage C
   table before any stage C row. Proposed: the rows of stage C that no stage B
   result can remove (each family on 350 hours, for every family whose
   35-hour run trained without failing; the demonstration-level policies on the
   released weights) start in week 2 on GPUs that would otherwise be idle, as
   layer 2, and stop if the stage C table drops them. The GPU-hours at risk are
   ones that would have been idle. Approved.
2. **The design side's cluster.** Proposed: packages E1, E2, E3 and M1 on at
   most 16 `lowprio` GPUs, run by sessions started on that cluster. Approved,
   at the cost of GPUs taken from the other project on that partition. The
   evaluation line's launcher session runs E1 to E3, the method line's
   launcher session runs M1; the 16 GPUs are a cap for both together.

The second pillar of the method line (session A) was approved by the project
lead on 2026-12-07 with both bases (coordination document, Section 2, item 8).

## 7. What changes in the plans

- Coordination document, Section 6a, and session C's plan, Section 4, item 4:
  item 8 (Section 1 of this document).
- Session B's plan: the rows of published methods of B2 to B5 start when B0 (c)
  reproduces. Session A's plan: the rows of the unmodified bases on all six
  tasks start when A0 reproduces.
- Session C's plan: the rows without a robot step start on day 2; the timing
  runs continue as stage B runs; decisions 1 and 2 are listed as open with
  their defaults.
