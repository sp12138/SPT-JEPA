# Plan for session B: the planning family made principled, the two variants without a decoder

Written 2026-12-07 by the design side and redesigned the same day after the
project lead's third message, then again after the fourth (the argument for
every base, and its failure cases as the evidence). Status: approved by the
project lead on 2026-12-07. Read `2026-12-07-shared-sessions-00-coordination.md` ("the
coordination document") first, then this plan, then the common document and
the two variant documents it names
(`2026-12-06-arms-01-decoder-free-contrastive.md`,
`2026-12-06-arms-02-decoder-free-gaussian.md`). Where this plan and those
documents differ on order, mechanics, bases, benchmarks or limits, this plan
and the coordination document hold.

## 1. What this stream pursues

**Goal.** Make two published planning models principled: change their
training loss into the objective that the theory derives, and show that the
converted models overcome the failure cases the theory predicts for them. Both
results are in planning toward a goal image from recorded data, with no
reward:

1. *The content-and-geometry model of Ren et al., made principled*
   (coordination document, Section 7.1), the published method closest to the
   spread-based variant, in its own setup. Its two failure cases: without a
   slowness term and a gated residual predictor, its variance floor loses
   slowly changing content such as the pushed block's pose (published); and,
   predicted and not yet seen, a floor that asks for spread in every direction
   must fill a representation of 1,024 numbers although the scene has a few.
   Show that the objective keeps the block's pose and the cube's height and
   plans as well as the full method without those two parts, and that this
   does not change as the representation grows from 128 to 1,024 numbers. For
   the spread-based variant, and for the contrastive variant in the same code.
2. *The public JEPA baseline, made principled* (Section 7.3 there): the
   baseline converted with each of the two information terms, against the
   unmodified baseline on the tasks of its suite that still separate methods,
   and across representation sizes, its predicted failure case.

Also: the loss modules and the readers that session A uses.

The method, for a representation s_t = m_t + SIGMA * eps_t of frame x_t, with
m_t the encoder's output and eps_t fresh Gaussian noise for every frame:

    loss = BETA * rate - R + 0.5 * ||m_t||^2,        BETA a hyperparameter
    rate = KL( N(m_t, SIGMA^2 I) || N(mu_t, diag v_t) ),   (mu_t, v_t) from the predictor
    R    = 0.5 * logdet( I + Cov(m) / SIGMA^2 )          (spread-based variant)
    R    = contrastive estimate of I(x_t; s_t)          (contrastive variant)

In words: the information term R rewards the representations of different
frames for being distinguishable through the noise. The rate charges, at the
weight BETA, everything a representation takes from its frame that the
predictor could not forecast from the past. Content that the past predicts,
such as a block that rests or moves slowly, costs almost nothing to keep.
Content that is redrawn at random in every frame can never be forecast, so it
costs its full amount. The last term keeps the scale bounded. BETA is tuned;
no value of it is required.

**Measure.** The conversion table of each base and task (coordination
document, Section 8): the converted model beside the base, with the paired
difference and its 95 percent interval, and the readouts of the true state.

**Status.** Nothing has been run under this plan.

## 2. What you already have, and what is different from the direction you closed

You have the native LeWM training and planning harness, its state readers, and
the record of the decoder-free direction you closed on 2026-11-26
(`runs/lingjing_goals/B/CLOSEOUT.md`): an objective that rewarded information
did not by itself hold the block, and the three-epoch recipe reached 110 and
98 of 300 against native LeWM's 245 and 220. Read your closeout again before
milestone B1 and note in `PROPOSALS.md` what applies to the loss above and what
does not.

What is different now, and decided (do not carry the old settings over):

| Earlier direction B | This plan |
|---|---|
| a state relative to an anchor frame | no anchor: each frame is encoded on its own |
| noise correlated across frames (`rho` = 0.8) | noise independent across frames; the theory needs that |
| the predictor read noisy representations | the predictor reads the past encoder outputs without noise by default; the noisy form is run once as a check |
| the rate as a squared error with a fixed variance | the KL with a predicted variance, at a tuned weight |
| a log-determinant of changes inside one window | the log-determinant of the encoder outputs over the whole batch, across recordings |
| statistics across recordings needed a question first | both variants use one (decided): the contrastive estimate compares frames across the batch, the closed form uses the batch covariance |
| PushT in the public baseline's protocol | the harder protocol of the content-and-geometry paper, and the unsaturated tasks of the baseline's suite |

If a house rule of the machine owner forbids a statistic across recordings in
a batch, say so to the design side at once: both variants need one.

Published facts to keep in view (survey notes `refs/2026-12-07-L-...md` and
`refs/2026-12-07-N-...md`):

- The content-and-geometry paper states that a loss of this kind "also
  penalizes unexplained target variance", so that removing unpredictable
  directions lowers it, and that its variance floor "can discard slowly
  changing, hard-to-predict factors, such as the pose of a manipulated object".
  The variants here will be asked whether they share that side effect. The
  readouts of the block's pose and of the cube's height are the answer.
- Published world models without a decoder weight the term that corresponds to
  the rate at 0.1 or less of their term against collapse. So the grid of BETA
  starts well below 1.
- One published replacement of the public baseline's regulariser by a
  contrastive term that compares the forecast with the next representation
  reached 62.5 percent on PushT against 93.2 for the unmodified baseline
  (arXiv 2608.17542). The contrastive variant here differs (noise on the
  representation, the frame's own representation as the thing compared, a
  weighted KL); say in your report whether it escapes that result.
- A success rate from 50 episodes has a standard error of 4 to 7 points. Hence
  the seeds, episodes and paired tests of the coordination document, Section
  7.4.

## 3. Decided for this stream (closed)

- Everything in Section 2 of the coordination document.
- 2026-12-03, the project lead on the contrastive form: "I like this contrastive
  line and it may lead to a brandnew design in its own". Candidates chosen as
  the nearest frames in representation space are not used.
- 2026-12-06: the project lead reads the framework without a decoder as "two
  proposals: one is contrastive learning, and the other is variance-based".
  They are two ways of computing the same term; this stream carries both.
- 2026-12-07: "the setup from Ren (we have reproduced) may for instance serve
  as the base for the spread arm", and the public baseline is improved "as one
  arm".
- 2026-12-07: the argument for every base is that "we make their method
  principled", and the empirical benefit is shown by "how our model may
  overcome their failure cases". The size series is one of them.

## 4. Milestones

Machines: dev14 and dev15 (coordination document, Section 6). GPU use, leases,
borrowing and packing: coordination document, Section 6a; every job you launch
resumes from its last checkpoint. Seeds, episodes and what counts:
coordination document, Section 7.4.

| Id | Work | Done when |
|---|---|---|
| B0 | First two days. Campaign root `runs/lingjing_goals/method/B/`; your lines in `MACHINES.md`. (a) `arms/losses/rate.py`, `scale.py`, `init.py`, `info_logdet.py`, `info_nce.py` with the unit checks of Part A of the two variant documents; tag `losses-v0` within the first day. (b) The readers of Section 5.1; tag `kit-v1`. (c) Bring up the content-and-geometry setup (Section 5.2) and re-run its two published rows on PushT, two training seeds each. Measure how busy one run keeps a GPU and its hours. | the unit checks pass; the two rows fall inside the spread of the project's earlier reproduction and of the paper (Section 5.2), or the gap is reported after three days |
| B1 | Screen the two variants in that setup (Section 5.3). | one chosen setting per variant, with the screen's table |
| B2 | Headline rows on PushT (Section 5.4): the variance floor alone, the paper's full method, the spread-based variant, the contrastive variant. | the table with paired differences and intervals, and the readouts of the block's pose |
| B3 | The same four rows on Cube (all goals, and goals that move the cube at least 4 cm) and on the hard goals of the medium maze. | both tables, with the readout of the cube's height |
| B4 | The size series, failure case 2 and a headline result (Section 5.5); it may start beside B3 once B1 has chosen a setting. | the series table |
| B5 | The reference table on the public JEPA baseline, with its size series on Cube (Section 5.6). | both tables with paired differences and intervals |
| B6 | For a base on which the converted row holds: the two-by-two table of what each change contributes, and the supporting noise test (Section 5.7). | both tables |

B1 starts as soon as B0 (a) and (c) are done. B5 may start beside B2 when GPUs
are free. The rows of the published methods in B2 to B5 need no screen: the
variance floor alone and the paper's full method in all seeds on PushT, Cube
and the medium maze, the same two rows at every size of B4, and the public JEPA
baseline on OGBench Scene, Cube and PushT in five seeds start as soon as B0 (c)
reproduces, as layer 2 (coordination document, Section 6a, item 8). Every
candidate of a screening round is launched at once. After B6: the backlog of Section 7. Free GPUs are filled by the
rules of the coordination document, Section 6a.

## 5. The work in detail

### 5.1 Loss modules and readers (milestone B0, parts a and b)

- Loss modules: common document, Section 6, and Part A of the two variant
  documents (the code sketches and their unit checks).
- `arms/eval/`: the two readers (ridge regression; a network with two hidden
  layers of 256 units), reading the representation with a fresh draw of its
  noise at fitting and at scoring. For a model trained without noise, its
  encoder outputs are scaled by one number to unit average variance and the
  same noise is added. The score is between 0 and 1 (R^2 for a continuous
  quantity; accuracy above chance for a discrete one). The noise score, the
  true-state score and usage (coordination document, Section 8). One function
  that takes a model's exported encoder outputs and the stored true quantities
  and writes `metrics.json` with the reader's size, training set and seeds.
  Checks before the tag: on the stored true state read through the noise every
  quantity scores above 0.98; on an untrained encoder the scores are recorded
  as the floor. Only you change these files; every result records the tag.

### 5.2 The content-and-geometry setup (milestone B0, part c)

The paper has no released code. The project reproduced its model in the
paper's own setup; that code is under `third_party/content-geometry-setup/` on
the fetched branch, with a README that gives the commands. It is derived from
the public code of DINO-WM and LpWM (MIT licence) and uses DINO-WM's public
PushT data.

- The model as reproduced: an encoder of five residual blocks with a pooled
  output of 128 numbers per frame, a predictor of depth 6 that is given a
  10-number embedding of the action, 50,000 updates at batch 32. Its loss: a
  forecast error, a one-sided floor on the standard deviation along 1,024
  random directions at weight 100, and in the full method a slowness term on
  the last eighth of the dimensions at weight 0.01 and a gated residual
  predictor. Several settings that the paper does not give were guessed and
  are listed in the configuration file (an output normalisation of encoder
  and predictor among them).
- Planning as in the paper: start and goal from held-out recordings,
  replanning at every frame, actions bounded.
- Reproduced so far, PushT, two training seeds of 150 episodes each: 72.0 and
  60.0 percent for the variance floor alone (paper 75.0 +/- 8.6); 87.3 and
  80.0 for the full method (paper 87.3 +/- 3.8). About 2.4 GPU-hours per run
  with its planning, measured on H200 (1 h 55 min of training, 30 min for the
  three planning seeds). The README's commands are the ones that produced
  these numbers; the copy passes its CPU checks, and training and planning
  have not been re-run from it.
- Cube and the mazes of that paper were not reproduced yet. Set them up from
  the paper's description and the subpackage for other tasks in the same code.
  If one of them is not running after two days of work, report it and go on
  with the others.

### 5.3 The conversion in this setup, and its screen (milestone B1)

The converted model keeps the encoder, the predictor, the data, the budget and
the planner of 5.2. It changes: fixed noise on the encoder's output; the
forecast error replaced by the KL to a predicted mean and variance (one added
variance head); the floor replaced by the information term; no slowness term;
no gated residual predictor. An output normalisation that fixes the length of
each representation is admissible (common document, Section 5.7); set `SIGMA`
to one tenth of the average standard deviation of a dimension, and note what
you did with the scale term.

The screen, as the common document, Section 5.8:

- Round 1, one seed, a quarter of the budget, on PushT: `BETA` in (0.03, 0.1,
  0.3, 1, 3, 10), for each of the two information terms; for the contrastive
  one also the number of frames it compares per update (the batch, and a
  memory of recent encoder outputs four times as large). Read: usage, the
  readouts of agent and block, planning on the selection planning seed. The
  saturated U-maze may be used first, as a faster check that a setting trains
  at all.
- Round 2, the best third, two seeds, half the budget.
- Then one setting per variant goes to B2.

Predict in each queue entry what the readouts of the block will show; your
closeout is the warning.

### 5.4 Headline rows (milestones B2 and B3)

Four rows: the variance floor alone; the paper's full method; the spread-based
variant; the contrastive variant. Six training seeds each, three planning
seeds of 50 episodes, settings chosen on a separate planning seed; every row
scored on the same episodes. Reported: success per seed; the paired
difference of each variant against the full method, with its interval; the
readouts of the block's pose and of the agent, by the paper's protocol and by
the readers of 5.1. This is failure case 1. What the theory expects: both
variants keep the block and, on Cube, the cube's height; they beat the floor
alone and reach parity with the full method, without its two added parts.
Whether they do is the finding either way.

### 5.5 The size series, failure case 2 (milestone B4)

The floor alone, the full method and the two variants at representations of
128, 256, 512 and 1,024 numbers, on PushT and Cube, three seeds, with the same
`BETA` at every size. Reported: success, readouts, the number of dimensions in
use, how the variance is spread over the directions, and how well distances
between representations follow distances between true states (the planner
uses them). The prediction: the floor asks for spread along every direction,
so as the size grows the floor-based rows must fill directions with content
that is not the true state, or fold the true state through all of them, and
lose success or readouts; the variants' information term has diminishing
returns, so the directions they do not need stay at the level of the noise and
they stay level. Nothing published says how the paper's method moves with
size, so its rows are measured, not assumed. Check what the output
normalisation does at each size: a normalisation that fixes the length of each
representation changes how the floor acts.

### 5.6 The reference table on the public JEPA baseline (milestone B5)

The baseline's loss as published: a squared error between the predictor's
output and the next frame's embedding, plus a Gaussian regulariser on the
embeddings at a weight of about 0.1. Two details of the base that matter: its
predictor needs its dropout of 0.1, and its planning falls when the embedding
has fewer than about 184 dimensions. Check the last operation of its projector
in the code you run: if it is a batch normalisation, every dimension is forced
to unit variance (common document, Section 5.7); run the conversion with it
moved before the last linear layer, and once with it kept.

- Rows: the baseline as published; the baseline converted with the
  spread-based term; with the contrastive term.
- Tasks: OGBench Scene and Cube, in the pipeline of the fork
  `jackboyla/action-contrastive-jepa` (MIT), which has both with matched
  settings. PushT on clean frames as one row. Published for the baseline on
  Scene and Cube: 58.0 and 66.2; for that fork's contrastive action loss: 80.0
  and 78.8.
- Screen on Cube at a quarter of the budget, as in 5.3; then five training
  seeds, 150 episodes each, paired.
- The size series, the baseline's predicted failure case: its Gaussian
  regulariser asks every number of the embedding (192 as published) to look
  Gaussian, so a larger embedding must be filled with something. The three
  rows at 192, 512 and 1,024 numbers on Cube, three seeds, the same `BETA` at
  every size, reported as in 5.5. The baseline's own test of size went only
  downward, where planning falls below about 184 numbers.

### 5.7 What each change contributes, and the supporting noise test (milestone B6)

- The two-by-two table, on PushT in the setup of 5.2 at the screening budget,
  two seeds: forecast error or KL in one direction, floor or information term
  in the other. Two cells exist from B1 and B2; run the other two.
- The supporting noise test (coordination document, Section 7.5), same task
  and budget: clean frames; a patch showing a different small natural image in
  every frame; the patch showing one image fixed within a recording. Rows: the
  full method and the two variants. Read: the noise score for the image in the
  patch, and success. Predicted: the variants do not hold the image that is
  redrawn and do hold the one that is fixed.

### 5.8 Effort limits, and what to try when a step fails

The search programmes are Section 7 of the two variant documents (collapse at
the values of BETA that drop noise; the contrastive estimate saturated; the
covariance inflating; planning below parity with good readers; the block not
held). The limit of B1: its two rounds and at most eight further entries from
those programmes per variant. When it is reached without a setting at parity,
write the milestone report with the best model so far and go on with it. A
technique of a published method (a floor, a normalisation, a lower clip of
the KL, a schedule of BETA) is admitted as the common document, Section 5.7,
says: a few lines of justification in `PROPOSALS.md` and one run with and one
without it. A variant that is still more than 10 points below the full method
after B2 is reported, and its GPUs go to the other variant and to B5.

## 6. Design freedom

The common document, Sections 5.6 and 5.7: two conditions may not be broken in
a reported model (each frame encoded on its own with independent noise;
nothing computed from a frame in the forecast of that frame). Everything else
is yours to choose by what helps, BETA included: minor tactics freely,
techniques of published methods with a short justification and a run with and
without.

## 7. Backlog (always available)

More seeds behind every reported row; the other tasks of the paper; the
converted model started from the trained weights of the paper's full method,
to see whether training goes on smoothly under the objective; the categorical
form of the information term (the contrastive variant's document, Section
4.5) if the design side passes on a result that supports it; the planner's
cost as the likelihood of the goal's representation under the rolled
forecast, against the squared distance.

## 8. Risks and responses

- *The block or the cube's height is lost.* This is the published side effect
  of the nearest method and the main risk. Measure first: the readout through
  the noise and without, the scale at which the content is written, usage.
  Then the programmes of 5.8. Report the measurement with the result.
- *The setup does not reproduce on these machines.* Report the gap after three
  days and continue with the rows you have; a converted model is still
  compared with the base as it runs here.
- *The converted model only matches the full method.* That is failure case 1
  overcome: the floor alone's loss of the block repaired with two parts fewer.
  Report the interval against both.
- *The floor-based rows do not fail as the size grows.* Then failure case 2 is
  not shown in this setup; report it as it is, with the spread of the variance
  over the directions and the distances, and look first at the output
  normalisation before concluding.
- *Seed spread hides everything.* The paper's own spread is 4 to 9 points.
  Add seeds from the backlog before concluding.

## 9. What to report

As the coordination document, Section 10. Every milestone report gives the
conversion tables as far as they are filled, the readouts beside every success
number, the paired differences with their intervals, and for the contrastive
estimate its value over the logarithm of the number of frames it compares.

## 10. Starter prompt

> You are session B of the method line. Fetch the branch
> `lingjing/method-variants-20261207` of the shared repository and carry out
> `docs/lingjing/handoff/2026-12-07-shared-sessions-B-decoder-free-variants.md`
> after reading `2026-12-07-shared-sessions-00-coordination.md` in the same
> folder. These two replace your earlier goal and plans; an older plan that
> reaches you later is superseded. The decisions in their "decided" sections
> are settled. Set milestones B0 to B6 as your standing goal, deliver the loss
> modules and the readers first because session A uses them, keep your GPUs
> busy from your `QUEUE.md`, follow the coordination document's Section 6a for
> every GPU (resumable jobs, leases, packing), and continue to the backlog
> without waiting. If a step conflicts with the house rules of the workspace,
> skip that step, record it, and go on with the rest. Write each queue entry's
> predictions before launch, record as Section 10 of the coordination document
> says, and report at each milestone in at most 150 words.
