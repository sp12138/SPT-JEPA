# Arm 1 (variant V1): no pixel decoder, a contrastive estimate of the information term

Hand-off document 1 of 4, written 2026-12-06, revised the same night with the
terms the project lead fixed, and revised on 2026-12-07 with the common
document (what an arm may use, existing methods as a base, the choice of
benchmark, synthetic gates that do not hold an arm up). Read
`2026-12-06-arms-00-common-foundation-and-test-bench.md` ("the common
document") first: it holds the terms, the theory, what is fixed and what is
free, the shared skeleton, the measurements, the gates, the limits and the
reporting rules. This document adds what is specific to this arm. Paths are
relative to `~/code/SPT-JEPA`.

## 1. Goal, measure, status

**Goal.** A world model with no pixel decoder, trained end to end from pixels on

    J(q) = R(q) - beta * KL( q(s_t | x_t) || p_theta(s_t | C_t) ),      beta a hyperparameter,

with R a contrastive estimate of I(x_t; s_t) from the batch, that climbs the
ladder of gates of the common document (Section 10) to its end and fills its
row of the scenario table (common document, Section 5.4).

In words: the arm rewards the representations of different frames for being
distinguishable through the posterior noise, and charges, at a tuned weight,
everything a representation takes from its frame that the past did not already
supply.

What the theory predicts for this variant (the theory document, Sections 4.5 and 4.6): it
assumes no shape for the representation, so it follows the exact keep rule; it
cannot register more than ln N nats; it should do best on content that is
discrete or multi-modal and of small total entropy, and lose content when the
true state holds more than ln N nats.

**Measure of distance from the goal.** The highest gate passed; at that gate
LEAK and COVER; on benchmarks, planning success against `sigreg` and `vfloor`
from the bench; this arm's row of the scenario table. Two numbers specific to
this arm are reported with every result: the *saturation* of the estimate (its
value over ln N) and the *usage* of the kept dimensions (standard deviation of
the encoder mean over `SIGMA`).

**Status.** Proposed plan. The arm was decided by the project lead on
2026-12-06; starting it and its GPU limit are open (common document, Section 3).
Nothing has been run.

## 2. Decided for this arm (closed)

- Everything in Section 2 of the common document.
- 2026-12-03, the project lead on the contrastive form: "I like this contrastive
  line and it may lead to a brandnew design in its own".
- 2026-12-04: candidates chosen as the frames nearest in representation space
  are not used ("This seems to have already assumed some semantics in the latent
  space, so it is a chicken-and-egg problem"). Candidates from other recordings
  and from the same recording are accepted.
- 2026-12-06: the two contrastive forms on record are one loss. They differ only
  in the mixture that stands for the distribution of the representations
  (Section 4; confirmed by the theory session, working record 12.4 a).
- 2026-12-07: an existing method may be the base of this arm. The project lead
  suggested arXiv 2610.10013, "maybe related to contrastive and
  discretization" (Section 4.5).

## 3. Still open

Nothing beyond Section 3 of the common document.

## 4. The method of this arm

### 4.1 The estimate

For the N frames of a batch that have a forecast, with encoder means m_j and
representations s_i = m_i + SIGMA * eps_i:

    l_ij = - ||s_i - m_j||^2 / (2 SIGMA^2)                 log-density of s_i under the posterior of frame j, up to a constant
    R    = mean_i [ l_ii - logsumexp_j l_ij ] + ln N        estimate of I(x_t; s_t), in nats

In words: each representation must be more likely under the posterior of its
own frame than under the posteriors of the other frames in the batch. This is
the InfoNCE bound with the posterior density itself as the critic, so nothing is
learned in it and `SIGMA` is its temperature. It is a lower bound of
I(x_t; s_t) for any encoder, and it cannot exceed ln N (Poole et al. 2019).

The loss is the skeleton of the common document, Section 6:

    loss = BETA * mean(rate) - R + mean(0.5 * ||m||^2)

Code sketch (the bench ships it as `arms/arms/losses/info_nce.py`; this arm
owns that file on its branch):

    def info_nce(s, m, sigma):
        # s: [N, d] representations of the scored frames; m: [N, d] their encoder means
        logits = -torch.cdist(s, m).pow(2) / (2 * sigma ** 2)
        return (logits.diagonal() - torch.logsumexp(logits, 1)).mean() + math.log(len(m))

### 4.2 The second mixture (same loss)

    l'_ij = log N( s_i ; mu_j , diag v_j )                  log-density of s_i under the transition prior of frame j
    R'    = mean_i [ l'_ii - logsumexp_j l'_ij ] + ln N      estimate of I(s_t; C_t), paired with lambda = beta - 1

In words: the forecast must pick its true next representation among those of
the batch. With the rate added, this is the same loss as 4.1 except that the
distribution of the representations is represented by the batch's transition
priors in place of its posteriors. Its cap of ln N applies to the predictive
part of the information only, and its value depends on the predictor.

### 4.3 What the theory says about this variant

- *Removal.* For the exact information term the price of noise is 1, so
  frame-specific noise is excluded for every beta > 1 (common document, Section
  5.3). The estimate is a lower bound of the exact term, so a nat of noise earns
  at most one nat and costs beta. This is a statement about the exact term; in
  experiments beta is a hyperparameter, and the value at which the dot leaves
  is measured, not assumed (common document, Section 5.6). Standing: for the fixed-variance posterior all arms use, proved only
  for noise that adds to the mean.
- *Keeping.* A component c is kept iff its predictable share exceeds
  lambda / (1 + lambda), that is, iff beta < H_c / H_c^inn. For binary switches
  with flip probability 0.4, 0.3, 0.2, 0.1 the switch-over is at beta = 1.03,
  1.13, 1.39, 2.13. This arm is the one expected to reproduce the first row of
  the ladder table (common document, Section 8.1): 5, 4, 3, 2, 1 switches at
  beta = 1.02, 1.1, 1.25, 1.75, 4.
- *The cap* (the theory document, Section 4.5; a reading, not a theorem). Model the estimate as
  min(I(x_t; s_t), ln N). Below the cap the keep rule is unchanged; at the cap
  no further component with an innovation is kept, however predictable. For
  N = 1,024 the cap is 6.93 nats, which a single position on a 32 by 32 grid
  already reaches. So on worlds with continuous content this arm holds positions
  more coarsely than the scale term alone would allow, and on `rich` (12.5 nats
  of true state) it is predicted to lose content: about (ln N - ln 4) / ln 2
  of the 16 switches survive, that is 6, 8 and 10 at N = 256, 1,024 and 4,096.
- *The local minimum at zero* (the working record, Section 12.4 b). For exactly predictable
  content written at standard deviation a, with a trained predictor that reads
  one sampled past representation and u = a^2 / SIGMA^2,

      loss(a) - loss(0) = (beta/2) ln( (1 + 2u) / (1 + u) ) - 0.5 ln(1 + u) + a^2 / 2,

  which is positive for small a exactly when beta > 1 - SIGMA^2. Holding the
  content pays only above a = 0.34 SIGMA at beta = 1.1, 0.82 SIGMA at 1.5 and
  1.8 SIGMA at 2.5. In words: content that has fallen below the noise cannot
  climb back, because two noisy copies of small content share almost no
  information. If the predictor reads past encoder means without noise, the
  first term is 0 and the difference is negative for every small a: there is no
  trap. This is one of the two reasons why the noise-free context is the
  default. (The noise-free case is a design-side calculation of 2026-12-06, not
  checked by the theory session.)
- *The cost of a sampled context.* With one sampled past representation, every
  dimension in use pays 0.5 ln 2 nats of rate per frame even when its content
  is exactly predictable, because the forecast inherits the context's noise;
  with `H_CTX` of them the cost is about 0.5 ln(1 + 1/H_CTX). Under the cap this
  limits the number of dimensions in use to about ln N over that cost.

### 4.4 Named constants of this arm

| Name | Default | Searched? | Reason |
|---|---|---|---|
| `N_MIX` | 1,024 on synthetic worlds | yes: 256, 1,024, 4,096 | the cap is ln N |
| `R_REC` by `F_FRAMES` | 32 recordings by 32 frames | yes | decides what the cap is spent on: which recording, or which moment within one |
| `MIXTURE` | posteriors (4.1) | yes: priors (4.2) | equally justified; run both |
| `CONTEXT` | encoder means without noise | yes: sampled representations | both are covered by the removal statement; the default removes the trap of 4.3 and the noise that was fatal on PushT in the earlier models (common document, Section 6); run both on the synthetic worlds |
| `BETA` | a hyperparameter | yes: a logarithmic grid, first values 0.1, 0.3, 1, 3, 10 | the common document, Sections 5.6 and 6; the cards below that name a value such as 1.1 do so because a prediction of the theory is stated at that value |

Everything else is the common skeleton.

### 4.5 Existing methods this arm may build on

The common document, Section 5.8, gives the rule. For this arm:

- *A categorical form of the information term* (from arXiv 2610.10013, the
  project lead's suggestion; literature note K of 2026-12-07 in
  `frontier/records/literature/`). Let the posterior be a categorical distribution
  over K codes, q(s_t | x_t) = Cat(pi(x_t)), and the transition prior another,
  Cat(pi_theta(C_t)). Then both terms of the objective are exact sums:

      I(x_t; s_t) = H( mean over frames of pi(x) )  -  mean over frames of H( pi(x) ),
      rate_t      = KL( pi(x_t) || pi_theta(C_t) )  =  sum_k pi_k(x_t) ln( pi_k(x_t) / pi_theta,k(C_t) ).

  In words: the information term is the entropy of the batch's average code
  distribution minus the average entropy of each frame's own distribution, and
  the rate is the KL between two categorical distributions. Nothing is
  estimated by contrast, so there is no cap at ln N; the cap is ln K per code,
  a size the designer chooses. No shape is assumed. With several codes per
  frame the sum of their terms counts content they share more than once. The
  paper trains this form on images, with the KL weighted ten times the
  information term at the end of a schedule (beta = 10 here), up to 7 billion
  parameters. A point for the theory session (the design side's reading, sent
  to it on 2026-12-07): for one code per frame the class of categorical
  encoders contains the noise-redrawn encoder q° of each of its members,
  because a mixture of categorical distributions is categorical. The removal
  statement would then hold in the class actually used, which is not so for
  the Gaussian encoder. This form is tried as card 0003a in Part B, as an
  estimate of kind F1 with a posterior of kind F2.
- *The published models nearest to this arm* (literature note H, and
  `frontier/records/literature/2026-12-03-D-contrastive-world-models.md`): the
  contrastive variant of Dreamer, CVRL, Contrastive Active Inference, PC3 and
  TPC. They weight the likelihood of the next representation at 0.01 to 0.1 of
  the contrastive term. How those weights read in this notation depends on
  which mixture their contrastive term uses (4.2); the entry in `PROPOSALS.md`
  works it out for the base it names. The modification is the KL with a
  predicted variance and a tuned weight.

## 5. Known weaknesses and how each is seen

| Weakness | Where it comes from | Measurement that shows it |
|---|---|---|
| The cap leaves the kept content near the noise, or drops content | ln N bound on any estimate that assumes no shape | saturation near 1; usage of kept dimensions below 5; the probe score through the noise well below the score from m_t; rollouts that contract; on `rich`, switches lost |
| Collapse at the start | the trap of 4.3 with a sampled context, while the predictor has not yet learned | usage of all dimensions falling below 1 in the first thousand updates and staying there |
| The cap is spent on the wrong content | batch composition | colour (fixed per recording) readable but pusher not, or the reverse, as `R_REC` by `F_FRAMES` changes |
| Published precedent of collapse above small weights | TPC weights the likelihood term 0.1 and reports collapse above (literature note H) | the fixed-beta runs of step 3 |

## 6. The work, in order

Work in a worktree `.tmp/wt-arm-contrastive` on branch `lingjing/arm-contrastive`,
created from the bench's tag `bench-v1-synthetic` (later brought onto `bench-v1`
when the PushT harness is ready). Write your own predictions on each card before
launching; the design side's predictions below are to be tested, not trusted.

**Part A. Implementation and unit checks (CPU, minutes). Gate U.**

1. Take over `arms/arms/losses/info_nce.py` and add the second mixture (4.2).
   The `CONTEXT` setting is part of the shared skeleton.
2. Unit checks in `arms/tests/test_info_nce.py`, on encoder means drawn as
   m ~ N(0, a^2 I_k) in k of d dimensions, the rest 0, with N = 1,024:
   - true information small against the cap (k = 1, a = 3 SIGMA: 1.15 nats):
     the estimate is within 0.1 nats of 0.5 k ln(1 + a^2 / SIGMA^2);
   - true information above the cap (k = 4, a = 10 SIGMA: 9.2 nats): the
     estimate is within 0.1 of ln N;
   - adding dimensions with m = 0 changes the estimate by less than 0.02 nats;
   - the gradient with respect to m vanishes (below 1e-3 of its unsaturated
     size) when all pairs are more than 8 SIGMA apart.

   Done when: the checks pass in a scheduler job. Gate U.

**Part B. Which values of beta train, and with which context? (`vec`, `core`; CPU.) Gate V.**

3. Card 0001. Fixed beta in (0.1, 0.3, 1, 3, 10), `CONTEXT` in (noise-free,
   sampled), d = 16, three seeds: 30 runs. Read LEAK, COVER, usage, and forecast
   quality at 1, 5 and 10 steps, each as a function of beta. Design-side
   expectations, to be tested and not required: the larger values train with
   the noise-free context; with the sampled context the largest may collapse,
   and forecasts of the pusher are worse at every horizon because its step is
   about the size of the noise; the dot is held at the small values and dropped
   at the large ones, unless the estimate is saturated by true-state content.
   Report the range of beta on which LEAK <= 0.1 and COVER >= 0.9 together.
4. Card 0002. For the better context of card 0001: `N_MIX` in (256, 1,024,
   4,096) by `R_REC` by `F_FRAMES` in (N by 1, N/8 by 8, N/32 by 32), the best beta of card 0001,
   d = 16. Read: saturation, usage, the score of colour against the score of
   pusher and block, rollout contraction. Choose `N_MIX` and the composition on
   development data.
5. If no value of the grid gives LEAK <= 0.1 and COVER >= 0.9 together with
   either context: the fallback of Section 7, entry R1, then R2, within the
   gate's effort limit (common document, Section 10). If the limit is reached,
   close the gate and report.
6. Card 0003, the claim on size. With the settings chosen so far and one value
   of beta: d in (8, 16, 32), three seeds each, beside `sigreg` and `vfloor`
   from the bench's reference tables. Gate V is this card.
6a. Card 0003a, the categorical form of Section 4.5 (optional; it does not count
   against the gate's effort limit). On `vec`-`core`, with the representation
   one code of K = 1,024 categories, and with 8 codes of 64 categories; beta in
   (1.1, 2, 10), the weight of the information term lowered linearly from 1 to
   1 / beta over the first tenth of training; three seeds. The readers are
   given a sampled code, as they are given a sampled Gaussian representation
   elsewhere. Read LEAK, COVER, and the entropy of the average code
   distribution against ln K. Design-side predictions: LEAK <= 0.1 at every
   beta; with one code of 1,024 categories the colour and a coarse position are
   held and COVER stays below 0.9 for the continuous factors, since 6.9 nats do
   not hold them; with 8 codes COVER >= 0.9. Report the result to the theory
   session with the point of Section 4.5.

   Done when: Gate V holds, or the budget of Part B is spent and the report says
   which prediction failed and what the diagnosis is.

   The conversion of a base (common document, Section 5.8; this arm's
   candidates are in Section 4.5) may start at any time and does not wait for a
   gate: write its entry in `PROPOSALS.md` before the first run on that base.

**Part C. The ladder of switches (`vec`, then `pix`, `ladder`; CPU). Gate L.**

7. Card 0004. beta in (1.02, 1.1, 1.25, 1.75, 4), d = 32, three seeds, on
   `vec`-`ladder`. For each switch and beta: kept (score >= 0.9), dropped
   (<= 0.1) or partial. Compare with the first row of the ladder table: the kept
   sets, their order, and the beta at which each switch is lost. Report the
   scale at which each kept switch is written, since the scale term moves the
   limits, and the saturation, since the rule holds only below the cap (the
   world holds at most 4.9 nats).
8. Card 0005. The same with the second mixture (4.2), and with `N_MIX` at a
   quarter and at 4 times the chosen value: does the cap move the limits or only
   the scale? This tests the reading of the cap in 4.3 and is reported to the
   theory session.

   Done when: Gate L holds on `vec`, or the deviation from the card is measured
   and explained (cap, scale term, partial keeping).

**Part D. Pixels and the scenarios of part B (`pix`; CPU, or one GPU per run if approved). Gate P.**

9. Card 0006. `pix`-`core`, d in (16, 32, 64), the settings of Part B, three
   seeds: Gate P. Then `pix`-`ladder` at d = 32 for Gate L on pixels.
10. Card 0007. Usage and rollouts on `pix`-`core`: probe scores from encoder
    means rolled 1, 5 and 10 steps; contraction. If rollouts contract (ratio
    below 0.8 at 5 steps), apply Section 7, entry R4.
11. Card 0008, the scenario this variant is predicted to fail. `rich` in both
    worlds, d = 32, beta = 1.1, `N_MIX` in (256, 1,024, 4,096), three seeds: how
    many of the 16 switches are kept. Predicted: about 6, 8 and 10; never all
    16. A count that follows (ln N - ln 4) / ln 2 is evidence for the reading of
    the cap; all 16 kept at N = 256 would contradict it. Report either to the
    theory session.
12. Card 0009, the other scenarios. `pix`-`small`, d = 32, beta = 1.1: the
    single-pixel switch should be kept (its predictable share is 0.278; the
    limit at beta = 1.1 is 0.091), whatever its size in pixels. `pix`-`dotgrid`,
    every cell (`DOT_SIZE` in (1, 2, 3, 4, 6, 8) by `K_DOT` in (4, 16, 64,
    256)), d = 32, two seeds: the dot's probe score through the noise in each
    cell, predicted below 0.1 in every cell; the flicker likewise. The
    generative arm draws the same map for a decoder on the frame's own
    representation, where the theory predicts a boundary; the maps side by side
    are one of the paper's planned figures.

    Done when: Gates P and L hold on `pix`, and cards 0008 and 0009 are read.

**Part E. PushT, clean frames (GPU; needs the approved limit). Gate B1.**

PushT is the first benchmark by default (common document, Section 8.4). If the
project lead changes it, Parts E and F apply to the new one.

13. Read first, and note in `PROPOSALS.md` what applies to this loss and what
    does not: the project's earlier control without reconstruction,
    `as_jepa_lewm/nce.py` (an InfoNCE critic that uses the encoder's own
    Gaussian score, with an anchor frame and the rate as squared error), and the
    records of the earlier campaign without a decoder on this pipeline:
    `experiments/lingjing_fullspec_20261102/CLOSEOUT_20261103.md` on branch
    `consolidate/20261121` (62 recipes without a decoder on PushT, none passed
    its screen; through the noise the pusher's position was read with R^2
    between 0.0001 and 0.15, while the estimated information stayed near 1.7 to
    1.9 nats) and finding F4 of the frontier direction
    `method-lines-consolidation` (by 2026-11-26 about 200 runs in 85 variants;
    the best planned 22 and 16 of 50 goals against 31 and 30 for the
    comparison). That campaign is the main empirical warning for this arm: an
    objective that rewarded information did not by itself hold the content the
    task needs. What is different here: no anchor frame, a rate with a predicted
    variance, a tuned weight on it, a noise-free context, and known-answer
    tests passed first.
14. Port: the bench's PushT harness with this arm's loss (the public baseline's
    encoder, projector and predictor, with the variance head added; common
    document, Section 6 and Part 0e). A base batch of 128 windows of 4 frames
    gives about 500 encoder means per update, a cap of 6.2 nats: raise the
    number of frames per update at a fixed total number of frames seen, and, if
    needed, hold the encoder means of the last `Q_MEM` updates as extra mixture
    components without gradient (Section 7, entry R3). Card 0010 fixes `N_MIX`
    on PushT by runs of 2,000 updates per setting, read by saturation and usage
    only.
15. Card 0011. Development runs at `EPOCHS_DEV` for beta in (1.1, 1.5) with the
    context chosen in Part B, and one run with the other context as a check,
    scored on the development planning seeds. Then the chosen setting at
    `EPOCHS_PUBLISHED` with three training seeds, scored once on the reporting
    planning seeds: the established planning protocol, the true-state probes,
    usage, saturation.

    Done when: Gate B1 holds, or its budget is spent.

**Part F. Overlays and sizes on PushT (GPU). Gate B2.**

16. Card 0012. The chosen setting at `EPOCHS_B2`, three seeds each: on clean
    frames at `D_BASE` and at 2 and 4 times `D_BASE`, with the `dot` overlay
    and with the `flicker` overlay; and with the `dot` overlay at the largest
    radius of the size series (8 percent of the image side), two seeds, where
    the prediction is the same as at 4 percent, because the removal does not
    depend on the size of the noise. Beside each number, the bench's `sigreg`,
    `vfloor` and `odec` under the same condition. On clean frames also report
    the saturation of the estimate: PushT's true state is continuous, and this
    is the regime in which the theory expects this variant to be the limited
    one (common document, Section 5.4).

    Done when: Gate B2 holds, or its budget is spent. The report states the
    baselines' numbers whatever they are.

**Part G. TwoRoom and Cube (GPU). Gate B3.**

17. Card 0013. As the bench's harness for these two becomes available: TwoRoom
    with the door redrawn per recording (the door's position must be readable
    and planning through the moved door must work), then Cube.

**Part H. Standing list (after B3, or while waiting for a harness).**

18. In this order, each as a card: the three ablations that remove one term of
    the loss at a time (information term, rate, scale) and the one that removes
    the posterior noise, on `pix`-`core`, to show the four predicted failures
    (the notation note, Section 3.6); the `jitter` world with `H_CTX` in (1, 3,
    8), where the representation should hold the jittered position and the
    forecast from a longer context should read the true position better than
    one representation does; the `collector` world if the bench has built it (it
    is optional; predicted: the noise the data-collection policy followed is stored, and
    forecasts are worse under actions chosen independently of it); a learned
    posterior variance per dimension.

## 7. The search programme: what to try when a step fails

Each entry carries its kind in brackets (common document, Section 5.7: F3 and
F4 are free; F1, F2 and F5 need an entry in
`arms/experiments/contrastive/PROPOSALS.md` with a justification and a check
with and without). Take them in order within a row. The arm may add responses
of its own under the same rule, including techniques of published methods.

| Failure seen | Responses, in order |
|---|---|
| R1. Collapse at the values of beta that drop the dot (usage below 1 everywhere) | Check that the context is the noise-free one. (F4) a larger learning rate for the predictor than for the encoder, at most 5 times. (F4) more context, `H_CTX` up to 8. |
| R2. Still collapses | (F4, documented fallback) beta raised linearly from 0.5 to its final value over the first tenth of training, then held; report the result with and without it. The maximisers at the final beta do not depend on the schedule; it loads noise first and unloads it later, which is shown only for content in separate dimensions (the working record, Section 12.4 b). (F5) Clipping the KL from below at k nats per frame, with k below the rate of the true state on the world card or lowered to 0 by the end of training; (F5) a variance floor with a weight below the bound of the common document's Section 5.7. Both are devices of published methods against collapse; the theory says when each is safe. |
| R3. Saturation near 1 and usage below 5 | (F4) more frames per update. (F1) the second mixture. (F4) a memory of recent encoder means as extra mixture components, without gradient, of size up to 64 times the batch; check once that the estimate with the memory agrees with a fresh large batch within 0.1 nats. (F1) the estimate split by the chain rule: which recording, plus which moment within the recording, each with its own candidates and its own cap. (F1) a bound between InfoNCE and the uncapped bound of Nguyen, Wainwright and Jordan (Poole et al. 2019, the interpolated bound), with its variance reported. |
| R4. Rollouts contract or leave the encoder's distribution | Check that the context is the noise-free one. (F4) the predictor fitted further on fixed representations with rollouts of 2 to 5 steps, the encoder untouched. Never noise added at every rollout step: that is a recorded failure of the earlier models. |
| R5. LEAK above 0.1 at the chosen beta | Check the positive control and the reader first. Then: is the noise held above the noise level (usage) or only in m_t below it? Then the larger values of beta. If the dot stays readable through the noise at beta = 2.5 with a trained predictor, report it to the theory session with the run: for this class of encoders the removal statement is proved only for noise added to the mean, and this would be the first evidence on the rest. |
| R6. COVER below 0.9 for one factor | Which factor? Fixed per recording: change `R_REC` by `F_FRAMES` toward more recordings. Moving: toward more frames per recording. The block only: check that the data contains enough contact. Several factors with saturation near 1: this is the cap; go to R3. |
| R7. Planning below parity with good probes | The planner's cost: the squared distance between the rolled mean and the goal's encoder mean (as the baselines), against the negative log-likelihood of the goal's representation under the rolled prior. Then R4. |

Not in a reported model of this arm (common document, Sections 5.6 and 5.7): an
encoder that reads more than one frame, or noise correlated across frames (T1);
anything computed from a frame in the forecast of that frame (T2); an EMA target or pretrained weights on the simulation track
(the project's standing rules); weights on the loss by action probabilities
(decision of 2026-12-07).

## 8. Limits

Those of the common document, Section 11, with this arm's share. Stop and report
when a part's budget is spent. A synthetic gate's budget is its effort limit (common document, Section 10): when it is reached the gate is closed and reported, and the arm goes on.

## 9. Risks and responses

- *The arm passes the probe gates but plans poorly because the cap keeps content
  near the noise.* This is the expected weak point. Report usage and saturation
  with every planning number; work through R3 before concluding.
- *The ladder deviates from the world card.* Measure before explaining: the
  scale at which each switch is written, the saturation, the partial scores. A
  consistent shift is a finding about the estimate, to be sent to the theory
  session, not a reason to change the card.
- *The scenario this variant is predicted to fail (`rich`) does not fail.* Then
  the reading of the cap is wrong or the estimate is not saturated; report the
  saturation and the count to the theory session. Do not tune the world until
  it fails.
- *A result contradicts a statement of the theory.* Report it as it is, with the
  run; look for the cause in the implementation and the estimate first; do not
  reword the statement.

## 10. What to report

As Section 12 of the common document: one report per gate, in the report form,
with the direction's record and the manuscript's experiment items updated first.
Every report gives the highest gate passed, LEAK and COVER there, saturation and
usage, this arm's row of the scenario table as far as it is filled, and the
GPU-hours used against the limit.

## 11. Starter prompt

> Carry out `docs/lingjing/handoff/2026-12-06-arms-01-decoder-free-contrastive.md`
> in `~/code/SPT-JEPA`, after reading
> `docs/lingjing/handoff/2026-12-06-arms-00-common-foundation-and-test-bench.md`
> (both on the main checkout). The decisions in their "decided" sections are
> settled. Claim the frontier direction `arm-contrastive`, work in the worktree
> and on the branch the plan names, and take the parts in order: A, B, C, D on
> CPU, then E to G once a GPU limit is approved, then the standing list H.
> A synthetic gate that is not passed within its effort limit is closed and
> reported and does not hold the benchmark parts up. Set your standing goal to
> the goal of Section 1 and keep working through the gates without waiting
> between them. Ask the project lead only about the open items
> of the common document's Section 3 or before crossing a limit. Write each
> card's predictions before launching, commit each verified step locally, push
> nothing, and report at each gate as Section 10 says.
