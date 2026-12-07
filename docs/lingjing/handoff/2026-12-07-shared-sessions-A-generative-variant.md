# Plan for session A: the Dreamer family made principled, and its failure under redrawn frames

Written 2026-12-07 by the design side and redesigned the same day after the
project lead's third message, then again after the fourth (the argument for
every base; both generative arms on DreamerV3). Status: approved by the
project lead on 2026-12-07, this pillar on a benchmark driven by a reward
included. Read
`2026-12-07-shared-sessions-00-coordination.md` ("the coordination document")
first, then this plan, then the common document and the variant document
`2026-12-06-arms-03-generative-forecast-decoder.md`. Where this plan and those
documents differ on order, mechanics, bases, benchmarks or limits, this plan
and the coordination document hold.

## 1. What this stream pursues

**Goal.** Make two well-known world models principled: change their training
loss into the objective that the theory derives, with nothing else added. On a
published benchmark in which the background is redrawn in every frame, both
fail, and the theory says why. Show that each converted model overcomes its
base's failure. Show also the data regimes of the two generative arms, on the
same base: with the decoder shown the frame's own representation (the
comparison, which is what current reconstruction models do), no weight on the
KL repairs the failure; with the decoder shown only the forecast (the
generative variant), no particular weight is needed. And show the theory's
other prediction: under a background video played in order, nothing is
gained.

The benchmark (coordination document, Section 7.2): control from pixels in
three conditions as published by StarWM (arXiv 2609.30667): clean frames; a
background video played in order; a background in which every step shows a
random frame of the episode's video. Published returns on Walker Walk, out of
1,000:

| Model | Video in order | Random frames |
|---|---|---|
| DreamerV3 (reconstructs every frame) | 327 | 517 |
| R2-Dreamer (no decoder; a second-moment term in its place) | 936 | 158 |
| StarWM (reconstruction limited to attended regions) | 905 | 851 |

The two bases and their conversions. For a representation of frame x_t and a
predictor that forecasts it from the past:

    DreamerV3 as published:         R = E log p( x_t | the frame's own representation, recurrent state )
    comparison, made principled:    R = E log p( x_t | the frame's own representation, recurrent state )
    generative variant (ours):      R = E log p( x_t | a sample of the forecast, recurrent state )

    R2-Dreamer as published:        R = a term on the cross-correlation between the frame's embedding and the model state
    spread-based variant (ours):    R = 0.5 * logdet( I + Cov(m) / SIGMA^2 )

    the three converted models:     loss = BETA * KL( posterior of the frame || forecast ) - R,   BETA a hyperparameter,
                                    with the posterior computed from the frame alone

In words: a decoder that sees a frame's own representation is helped by
anything the representation holds about that frame, a background redrawn at
random included, so the model is paid for storing it, and paid by the pixels
the background covers. Raising the weight on the KL does not separate the two:
the background, a few nats (which frame of the episode's video is shown) that
explain most of the image, earns the decoder more per nat than the walker
does, so a weight large enough to drop the background drops the walker first.
This follows from Proposition 4.3 of the theory documentation (the weight at
which a reconstruction decoder drops noise grows with what the noise is worth
to it per nat) whenever the background is worth more per nat than the walker,
which the design side expects here and has not measured; the probes of A1
measure it. It is why the comparison is predicted to fail at every weight. A
decoder that sees only a forecast made before the frame cannot be helped by
what no forecast can know, so the generative variant drops what is redrawn at
any positive weight (Proposition 4.4). Without a decoder, the information term pays for whatever tells
frames apart, and only the weight on the KL makes unpredictable content cost
more than it earns; the published R2-Dreamer charges its encoder 0.1 per nat
with one nat free. A background video played in order is predictable, so the
objective keeps it and no gain is predicted there.

**Measure.** The conversion tables (coordination document, Section 8): each
converted model beside its base and beside the published rows, in the three
conditions, with intervals; and the probe scores of the small test without
reward (Section 5.2).

**Status.** Nothing has been run under this plan.

## 2. What you already have, and what is different from the renderer line

You have the code and the records of the renderer line (a state, a predictor
and a large pixel generator that also received an earlier raw frame). That
line is replaced by this plan; its diagnosis plan of 2026-11-28 stops, with
its receipts kept. This plan uses other people's released code for both
bases; nothing of the renderer model is carried over. Two of its lessons
still apply: a decoder that receives a raw frame makes the representation
unnecessary, and noise added at every step of a rollout destroys long-horizon
content.

## 3. Decided for this stream (closed)

- Everything in Section 2 of the coordination document.
- 2026-12-06: the generative variant is a full line of work, "the generative
  implementation of our principled method". A decoder on the frame's own
  representation is the comparison.
- 2026-12-07: "I believe we are comparing the two generative approaches." The
  kind of data on which the reconstruction model is right, frames with little
  noise, is "not very practical", which is to show "why current models might
  fail".
- 2026-12-07: the public JEPA baseline "may not be the best baseline for all
  arms (at least not for the generative arms)"; each variant takes "the most
  representative base closest to the design".
- 2026-12-07: the argument for every base is that "we make their method
  principled", and the empirical benefit is shown by "how our model may
  overcome their failure cases". The project lead agreed to this pillar on a
  benchmark driven by a reward.

## 4. Milestones

Machines: dev13, and dev6 for as long as the evaluation line lends it
(coordination document, Section 6). GPU use, leases, borrowing and packing:
coordination document, Section 6a; every job you launch resumes from its last
checkpoint. Seeds and what counts: coordination document, Section 7.4.

| Id | Work | Done when |
|---|---|---|
| A0 | First two days. Campaign root `runs/lingjing_goals/method/A/`; your lines in `MACHINES.md`. Bring up the benchmark and the two bases (Section 5.1), with a resume wrapper. Run each base once on Walker Walk in the three conditions for one million steps. Measure how busy one run keeps a GPU and its hours. | each base within the published spread on Walker Walk, or the gap reported after three days |
| A1 | The cheapest tests first (Section 5.2): in the unmodified R2-Dreamer and in the unmodified DreamerV3 under random frames, only the weight on the KL is raised. Then the small test without reward, for both bases and the three conversions. | the three tables |
| A2 | Screen the three conversions on Walker Walk with random frames (Section 5.3); for the comparison, the whole sweep of the weight is a result. | one chosen setting per conversion, and the comparison's curve over the weight |
| A3 | Headline, first on three tasks: Walker Walk and the two of the benchmark's other five on which the published bases fall most; three conditions (the comparison: clean and random frames); the three converted models; three seeds. | the table beside the published rows, with intervals |
| A4 | The other three tasks; five seeds where a cell's spread is wide; for a conversion that holds, the two-by-two table of what each change contributes (Section 5.4). | the full table |
| A5 | The contrastive variant through the contrastive option of the same code, if A3 holds for either conversion. | its rows |

A1 starts as soon as A0's base runs are in. The rows of the unmodified bases
(DreamerV3 and R2-Dreamer on all six tasks, three conditions, three seeds)
start as soon as A0 reproduces on Walker Walk, all at once and not three tasks
first, as layer 2 (coordination document, Section 6a, item 8); pack three or
four to a GPU if A0 shows one run leaves it mostly idle. After A5: the backlog of Section
7. Free GPUs are filled by the rules of the coordination document, Section 6a.

## 5. The work in detail

### 5.1 The benchmark and the bases (milestone A0)

- StarWM's repository (`zeqiang-zhang/StarWM`) holds its benchmark and copies
  of DreamerV3 and R2-Dreamer patched to the same environments. Read its
  licence file first. If it has none, or it forbids research use, write that
  to the design side and use the PyTorch tree `NM512/r2dreamer` (MIT), which
  has both models as options, with the two video conditions rebuilt from the
  paper's description: clips of the DMControl generalisation benchmark as
  background, played in order, or with every step showing a random frame of
  the episode's clip.
- Reference numbers on Walker Walk are in Section 1; DreamerV3 on clean frames
  is at 954 in the same table. Published cost for three seeds of one million
  steps: about 10 GPU-hours for R2-Dreamer and 37 for DreamerV3, on other
  hardware.
- Both bases are driven by a reward. They keep their reward and continue
  heads, their actor and their critic in every row.

### 5.2 The cheap tests (milestone A1)

1. *Does a larger weight alone repair the decoder-free base?* The published
   R2-Dreamer charges its encoder 0.1 per nat of KL, with one nat free. Under
   random frames, run it unmodified except for that weight: 0.1, 0.3, 1, 3,
   10, with and without the free nat, one seed each, Walker Walk, one million
   steps. This is ten short runs and it is the first thing to know: the
   authors of the benchmark write that this model's objective "offers little
   robustness when the temporal structure it relies on is destroyed", and
   nothing published says whether the weight is the reason.
2. *Does a larger weight alone repair the reconstruction base?* The same in
   the unmodified DreamerV3, with the weight of both sides of its KL scaled by
   1, 3, 10 and 30 and the free nat kept, one seed each, Walker Walk with
   random frames and with clean frames, half a million steps. Predicted by the
   theory: no weight brings the return under random frames near the clean
   return; at the larger weights the clean return falls as well, because the
   walker is dropped before the background. Read the probes of the background
   and of the walker's joint angles at each weight.
3. *The small test without reward (NoisyShape, in the same repository).* A
   shape whose form and colour follow the actions; its position and the
   background are redrawn at every step. Published: DreamerV3 keeps the
   redrawn position and loses the shape after 15 predicted steps; R2-Dreamer
   reads the shape poorly already at encoding. Run both bases and the three
   conversions over `BETA` in (0.1, 0.3, 1, 3, 10). Read the probe of the
   redrawn position (it should fall to chance) and of the shape (it should
   stay), at encoding and after predicted steps. Its variant with the shape
   moving at constant velocity is the predictable control: the position
   should then be kept.

### 5.3 The three conversions and their screen (milestone A2)

| Step | DreamerV3 into the generative variant | R2-Dreamer into the spread-based variant |
|---|---|---|
| 1 | the posterior of a frame is computed from that frame alone (as published it also reads the recurrent state, which summarises the past) | the same |
| 2 | the decoder is shown the recurrent state and a sample of the forecast, in place of the frame's own representation | its cross-correlation term is replaced by the log-determinant of the covariance of the encoder outputs |
| 3 | one KL with one weight `BETA` and no split with a stop-gradient; the free nat lowered to 0 by the end of training, or kept only as the common document, Section 5.7, allows | the same |

The comparison, made principled, is the generative variant's steps 1 and 3
without step 2: its decoder keeps seeing the frame's own representation. It
and the generative variant then differ only in what the decoder is shown.

Unit checks before any training (the variant document, Part A): for the
generative variant, the gradient of the reconstruction term of frame t with
respect to that frame's own representation is exactly zero. The base's
categorical representation may stay; say in `PROPOSALS.md` which form of the
information term you then use for the spread-based variant.

The screen, as the common document, Section 5.8, on Walker Walk with random
frames: round 1, one seed, a quarter of the steps, `BETA` in (0.1, 0.3, 1, 3,
10) for each conversion, with step 1 applied and not applied; round 2, the
best third, two seeds, half the steps. Then one setting per conversion goes
to A3. A1's results cut this grid down. For the comparison the sweep is not
only a screen: run its five values of `BETA` at the full budget, two seeds,
with random frames and with clean frames, and report the curve. It is the
test of the prediction that no weight repairs it.

### 5.4 Headline and what each change contributes (milestones A3 and A4)

Rows in every cell: the published numbers of DreamerV3, R2-Dreamer and StarWM
(marked as published); the two bases re-run here on Walker Walk; the three
converted models. Predicted by the theory: with random frames the generative
variant and the spread-based variant recover most of the gap to their clean
score, and the comparison stays near its base at every weight; with the video
played in order nothing is gained over the same model's base, and the
converted R2-Dreamer may even lose part of its base's 936, because the
objective keeps a video that the past predicts; on clean frames, parity for
all three. Report every cell, whichever way it goes.

For a conversion that holds, the two-by-two table on Walker Walk with random
frames at the screening budget: the published KL weighting or one tuned
`BETA` in one direction; the base's term or the variant's information term
(for DreamerV3: what the decoder is shown) in the other. For DreamerV3 three
of its four cells are rows above; only the forecast decoder under the
published KL weighting is new.

### 5.5 Effort limits, and what to try when a step fails

The search programme is Section 7 of the variant document, with the
techniques that Dreamer-style models already use (a lower clip of the KL, a
balance between the two sides of the KL, schedules) admitted as the common
document, Section 5.7, says. The limit of A2: its two rounds and at most
eight further entries per conversion. A conversion that is still below its
base under random frames after that is reported with its tables, and its GPUs
go to the other conversion. Never: any path from a raw frame, or from the
frame's own representation, into the decoder of the generative variant.

## 6. Design freedom

The common document, Sections 5.6 and 5.7. Two conditions may not be broken
in a reported model: each frame is encoded on its own, and nothing computed
from a frame reaches the forecast or the decoding of that frame. Everything
else is yours to choose by what helps, `BETA` included.

## 7. Backlog (always available)

More seeds behind every reported cell; the benchmark's remaining models as
further rows; the same conversions on the control tasks whose task-relevant
objects are shrunk to a few pixels, which the R2-Dreamer code calls
DMC-Subtle; the size of the representation in R2-Dreamer and in the
spread-based variant under random frames (its term asks every number of the
state for a direction of the embedding, so its failure is predicted to grow
with the number of them, and the variant's not); each conversion started from
its base's trained weights under
random frames, to see whether the objective takes the background out of a
representation that is already trained; in the planning family of session B,
a pixel decoder on the public JEPA baseline's backbone, shown the frame's own
representation or the forecast (the variant document, its PushT part).

## 8. Risks and responses

- *The comparison is repaired at some weight.* That goes against the theory's
  prediction for this regime. Report it with the probes of the background and
  of the walker at each weight. Look first at how much of the background the
  past predicts (within an episode all frames come from one video), then at
  whether the decoder's fixed variance or the free nat changes the price of a
  nat, before concluding.
- *The best published row stays far above ours.* StarWM reaches 851 under
  random frames with an attention module and two extra losses. The claim here
  is that the change of loss alone repairs most of the failure. Report the gap
  as it is.
- *A converted model loses its base's score under the video played in order.*
  The theory predicts no gain there and allows a loss. Report it with the
  readers' scores for the background; do not tune the test until it agrees.
- *Step 1 of the conversion, a posterior from the frame alone, costs return on
  clean frames.* It is the one change to the model and not only to the loss.
  Run every conversion with and without it in the screen, and say which rows
  satisfy the theory's first condition.
- *Part of the background stays predictable under random frames.* Within an
  episode all frames come from one video. The theory's statement covers only
  what is redrawn; the readers separate the two (which frame is shown, against
  which video the episode uses).

## 9. What to report

As the coordination document, Section 10. Every milestone report gives the
tables as far as they are filled, with the published rows marked, the
intervals, the probe scores of 5.2, and the hours per run.

## 10. Starter prompt

> You are session A of the method line. Fetch the branch
> `lingjing/method-variants-20261207` of the shared repository and carry out
> `docs/lingjing/handoff/2026-12-07-shared-sessions-A-generative-variant.md`
> after reading `2026-12-07-shared-sessions-00-coordination.md` in the same
> folder. These two replace your earlier goal and plans, the diagnosis plan of
> 28 November included; an older plan that reaches you later is superseded. No
> goal-conditioned action head is trained anywhere in this plan; the two base
> models keep the reward heads and policies they are published with. The
> decisions in the "decided" sections are settled. Set milestones A0 to A5 as
> your standing goal, keep your GPUs busy from your `QUEUE.md`, follow the
> coordination document's Section 6a for every GPU (resumable jobs, leases,
> packing), and continue to the backlog without waiting. Session C belongs to
> the evaluation line; do not assign it work. If a step conflicts with the
> house rules of the workspace, skip that step, record it, and go on with the
> rest. Write each queue entry's predictions before launch, record as Section
> 10 of the coordination document says, and report at each milestone in at
> most 150 words.
