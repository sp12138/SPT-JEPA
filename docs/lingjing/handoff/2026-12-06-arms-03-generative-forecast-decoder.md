# Arm 3 (variant V3): the generative variant, a pixel decoder shown only the predictor's forecast

Hand-off document 3 of 4, written 2026-12-06, revised the same night with the
terms the project lead fixed, and revised on 2026-12-07 with the common
document (what an arm may use, existing methods as a base, the choice of
benchmark, synthetic gates that do not hold an arm up). Read
`2026-12-06-arms-00-common-foundation-and-test-bench.md` ("the common
document") first: it holds the terms, the theory, what is fixed and what is
free, the shared skeleton, the measurements, the gates, the limits and the
reporting rules. This document adds what is specific to this arm. Paths are
relative to `~/code/SPT-JEPA`.

## 1. Goal, measure, status

**Goal.** A world model trained end to end from pixels on

    J(q) = E log p_phi(x_t | shat_t) - beta * KL( q(s_t | x_t) || p_theta(s_t | C_t) ),     shat_t ~ p_theta( . | C_t),     beta > 0,

that climbs the ladder of gates of the common document (Section 10) to its end
and fills its row of the scenario table (common document, Section 5.4). In
addition this arm runs variant V4, a decoder on the frame's own representation,
as the comparison (Part C, step 9).

In words: a pixel decoder draws each frame from the predictor's forecast of
that frame's representation, never from the frame's own representation and
never from a raw frame. What the past cannot know about a frame can then earn
nothing, so the representation has no reason to hold it, and the KL to the
transition prior charges it. This is the generative implementation of the same
objective as arms 1 and 2: the information term is measured against the next
frame itself in place of the model's own next representation.

What the theory predicts for this variant (the theory document, Sections 4.5 and 4.6): noise is
excluded for every beta > 0 and every decoder; it should do best when the true
state is large in pixels and predictable, when frame-specific noise is heavy,
and when a generator of frames is wanted; with a squared-error decoder of fixed
pixel variance it should fail on true-state content that is small in pixels and
partly random.

**Measure of distance from the goal.** The highest gate passed; at that gate
LEAK and COVER; on benchmarks, planning success against `sigreg` and `vfloor`
from the bench; this arm's row of the scenario table. Two numbers specific to
this arm are reported with every result: the probe score of the smallest
true-state object (the pusher) through the noise, and LEAK as a function of
training time.

**Status.** Proposed plan. The project lead decided on 2026-12-06 that this arm
runs "in parallel with the others", as "the generative implementation of our
principled method", with its theory following from the main theorem of the
framework; the theory session has since stated that theorem (the theory document,
Theorem 4.1, of which this variant is the case with price of noise 0). Starting
the arm and its GPU limit are open (common document, Section 3). Nothing has
been run in this form. The project's models of October and November 2026 are
relatives: they also decoded from the forecast, and their decoder received an
earlier raw frame as well (Section 4.4).

## 2. Decided for this arm (closed)

- Everything in Section 2 of the common document.
- 2026-12-06: the arm is a full arm, not a comparison. A decoder on the frame's
  own representation is the comparison.
- 2026-11-29, the project lead on the earlier design, whose decoder also read an
  earlier raw frame: it "keeps the full representation from us", it "imposes a
  strong constraint on the dynamic representation", and it "seems to weaken the
  predictor performance in the latent space". In this arm no raw frame reaches
  the decoder (condition T2 of the common document), so the representation has to hold the whole of
  what the frames say about the true state.
- 2026-12-04: a decoder trained on rollouts, presented as the contribution, is
  too close to reconstruction-based world models. This arm is therefore
  presented as one variant of the objective, with its theorem, and is judged by
  the gates and the scenarios, not by novelty of the combination.
- 2026-12-07: "I believe we are comparing the two generative approaches". The
  comparison with V4 belongs to the paper's part B: the regime in which V4 is
  right is "not very practical", which is to show "why current models might
  fail" and why the modified generative model of this arm should do better.
  "The insight that the fourth method only works when the beta is dependent on
  the dot size is worth conveying in a general form."
- 2026-12-07: an existing generative world model may be the base of this arm
  (Section 4.5).

## 3. Still open

Nothing beyond Section 3 of the common document. The comparison of the two
decoders is settled as part of the paper (Section 2) and is run by this arm.

## 4. The method of this arm

### 4.1 The loss

For each frame t that has a forecast, with the skeleton of the common document
(Section 6):

    mu_t, v_t = predictor(context)                      transition prior N(mu_t, diag v_t), v_t >= SIGMA^2
    shat_t    = mu_t + sqrt(v_t) * eps'_t               one sample of the forecast
    xhat_t    = decoder(shat_t)                         predicted frame
    mse       = mean over the batch and over the D pixel values of (x_t - xhat_t)^2
    R         = - (D / 2) * ln(mse)                     nats per frame, up to a constant
    loss      = BETA * mean(rate) - R + mean(0.5 * ||m||^2)

In words: the decoder is a Gaussian model of the frame with one variance for all
pixels, and that variance is set to its best value in closed form, which is the
mean squared error itself; the log-likelihood is then minus D/2 times the
logarithm of the error. Halving the error is worth the same number of nats
whether the error is large or small, so a small object matters once the large
ones are drawn well.

Why the decoder reads a sample and not the mean: the sample carries noise of
standard deviation at least `SIGMA`, so content must be written above the noise
to reach the decoder. That is what makes the scale of the representation
meaningful and lets an unused dimension sit at zero. This is the arm's default
and not a condition of the theory: noise of size `SIGMA` must lie somewhere
between the past frames and the decoder, either here or in the predictor's
context, because otherwise content could reach the decoder from far below the
noise, where the rate does not see it.

Code sketch (the bench ships it as `arms/arms/losses/info_fdec.py`; this arm
owns that file on its branch):

    def info_fdec(mu, v, frames, decoder):
        # mu, v: [N, d] transition prior of the scored frames; frames: [N, C, H, W]
        shat = mu + v.sqrt() * torch.randn_like(mu)
        mse = (decoder(shat) - frames).pow(2).mean()
        return -0.5 * frames[0].numel() * torch.log(mse)

A second decoder family is used where the theory's rules are tested (Part C):
the same decoder with a fixed pixel standard deviation `TAU`, with
R = - (sum of squared errors per frame) / (2 `TAU`^2).

### 4.2 What the theory says about this variant

- *Removal, for any decoder and any positive beta* (the theory document, Proposition 4.4
  and Theorem 4.1). With q° the encoder applied after the frame-specific noise has
  been redrawn,

      J(q°) = J(q) + beta * I_q(s_t; x_t | tau_t).

  In words: taking frame-specific noise out of the representation changes
  neither the forecast nor its joint law with the frame it is scored against,
  so the information term is the same for every kind of decoder, and the rate
  falls. Holding noise can only lose. Prediction: LEAK <= 0.1 at every
  beta > 0, for both decoder families. Condition (the working record, Section 12.5, item 1): the
  decoder receives nothing computed from frame t, no skip path and no recurrent
  quantity that has seen x_t. Standing: as for all arms, proved in the
  fixed-variance class only for noise added to the mean.
- *It is a bound of the predictive likelihood.* By Jensen's inequality,

      E log p_phi(x_t | shat_t)  <=  log of the model's density of x_t given the context.

  In words: the information term is a lower bound of how well the next frame is
  predicted from the past. The arm is a predictive information bottleneck whose
  target is the frame.
- *Keeping is weighted by pixels* (the theory document, Proposition 4.5 and its first note). In the simplified world
  of independent discrete components, a decoder of fixed pixel variance
  sigma_x^2 keeps a component c iff

      (V_c - V_c^res) / (2 sigma_x^2)  >  beta * H_c^inn,     V_c^res = E Var( pixels of c at t | what the decoder is given ).

  In words: a noise component (V_c^res = V_c) is never kept; a component that
  moves deterministically is kept as soon as it removes any pixel error; a
  partly random component is kept when the pixel error it removes outweighs the
  cost of its innovations. Because the decoder is given a sample of the
  forecast, the residual is larger than it would be given the context: for a bit
  that stays with probability 0.9, 0.148 of a total 0.25 against 0.090, so the
  gain from keeping it is 0.102 in place of 0.160. A decoder given the
  transition prior's mean and variance has the smaller residual and is still
  covered by the removal statement; it is allowed when the predictor reads
  sampled representations (the default of 4.1 on where the noise lies).
- *The fitted variance* (design side; the removal statement covers any decoder
  family, fitted variance included). With one fitted variance the gain of
  keeping c is (D / 2) ln( M / (M - (V_c - V_c^res)) ), with M the squared error
  without c. It grows without bound as c becomes the last unexplained content,
  so small true-state content is kept. For a decoder on the frame's own
  representation the same property keeps the dot at every beta (the working record,
  Section 12.5, item 4); for this variant it cannot, because the forecast never knows
  the dot.
- *No cap and no assumed shape.* The information term is measured against
  frames, so the weaknesses of arms 1 and 2 are absent. The price is the pixel
  weighting and the cost of a decoder.
- *The scale term also removes what earns nothing.* Content with no gain pays
  0.5 a^2 at any beta. So noise leaves even as beta goes to 0; beta decides
  which partly random true-state content is worth its innovations.
- *The comparison variant V4, in general form* (the theory document,
  Propositions 4.3 and 4.6; common document, Section 5.3). With the same
  decoder on the frame's own representation, noise is excluded only for

      beta  >  -D_n'(0) / (2 sigma_x^2),

  the squared pixel error that the first nat about the noise saves, over twice
  the pixel variance: n Delta^2 rho_K / (2 sigma_x^2) for a dot at one of K
  places, ||d||^2 / (4 sigma_x^2) for a region that flickers between two
  images. The same beta must stay below V_c / (2 sigma_x^2 H_c^inn) for every
  component of the true state. In words: for V4 the right beta depends on the
  size of the noise and may not exist, while for this arm every beta above 0
  excludes the noise. That one change, what the decoder is shown, is this arm's
  case against reconstruction-based world models. Steps 9, 9a and 13a test it.

### 4.3 Named constants of this arm

| Name | Default | Searched? | Reason |
|---|---|---|---|
| `DEC_LIK` | fitted variance (4.1) | yes: fixed `TAU` | the removal statement holds for any family; the fitted variance does not underpay small objects; the fixed one is the form the theory's keep rule is written for |
| `BETA` | 1 as the first value | yes: 0.1, 1, 10, 100 (and 1,000 on images) | with the fitted variance the information term is hundreds of nats per frame, so the useful range of beta is wide |
| `CONTEXT` | encoder means without noise | yes: sampled representations | as arms 1 and 2 (common document, Section 6); the decoder reads a sample of the forecast in both |
| `DEC_RES` | the encoder's input resolution | fallback: half | content invisible at the decoded resolution earns nothing |
| `K_FORE` | 1 (one-step forecast) | in the standing list | a forecast k steps ahead is another context (F3) |

The decoder is the mirror of the encoder (transposed convolutions; on `vec` a
two-layer network). Everything else is the common skeleton.

### 4.4 What differs from the project's earlier models with a decoder

| Earlier models (October and November 2026) | This arm |
|---|---|
| the decoder also received an earlier raw frame | the forecast only (T2) |
| a large pixel generator | the mirror of the encoder |
| the rate as squared error over 2 `SIGMA`^2 | the KL with a predicted variance |
| noise in the representations the predictor read; independent across frames it was fatal (8 percent of PushT goals), correlated it worked (87) | the predictor reads encoder means without noise by default |
| on TwoRoom the representation stayed unused (2 to 4 percent of goals) | to be measured; the raw frame that made it unnecessary is gone |
| about 90 percent of PushT goals | Gate B1 |

Their recorded lessons still apply: noise added at every step of a rollout
destroyed long-horizon content; rolled representations left the encoder's
distribution.

### 4.5 Existing methods this arm may build on

The common document, Section 5.8, gives the rule. Reconstruction-based world
models are variant V4: their decoder draws a frame from that frame's own
representation. The modification the theory prescribes is one change, what the
decoder is shown, with everything else of the base kept. Candidates, none
chosen: DreamerV3 (released under the MIT licence; it is trained online and
with a reward head; as a base it keeps both, and its entry in `PROPOSALS.md`
says so), and the project's own
forecast models of October and November 2026 (Section 4.4), whose code
runs on this cluster.

## 5. Known weaknesses and how each is seen

| Weakness | Where it comes from | Measurement that shows it |
|---|---|---|
| A small or faint true-state object is underpaid | the information term is counted in pixels | the pusher's probe score through the noise below the block's; worse with fixed `TAU` than with the fitted variance; the `small` world |
| Noise leaves slowly | the information term is hundreds of nats and the rate a few | LEAK falling with training time, faster at larger beta |
| Planning suffers from the decoder's gradient | published for two JEPA baselines (success 0.92 to 0.80 and 96 to 86 when a decoder loss shaped the model) | planning success against beta; the rank correlation of the distance between representations with the true distance |
| Rollouts leave the encoder's distribution | recorded for the earlier models | forecast quality at 5 and 10 steps; contraction |
| Cost | decoding every scored frame | seconds per update against the baselines |

## 6. The work, in order

Work in a worktree `.tmp/wt-arm-forecast-decoder` on branch
`lingjing/arm-forecast-decoder`, created from the bench's tag
`bench-v1-synthetic` (later brought onto `bench-v1` when the PushT harness is
ready). Write your own predictions on each card before launching.

**Part A. Implementation and unit checks (CPU, minutes). Gate U.**

1. Take over `arms/arms/losses/info_fdec.py` and `arms/arms/models/decoder.py`,
   and add the fixed-`TAU` family. The `CONTEXT` setting is part of the shared
   skeleton.
2. Unit checks in `arms/tests/test_info_fdec.py`:
   - *the decoder cannot see the frame it draws*: the gradient of the
     information term of frame t with respect to the encoder mean m_t of the
     same frame is exactly zero, and the decoder's inputs contain no tensor
     derived from x_t. This test guards condition T2 and stays in the suite for
     every later change;
   - the fitted-variance term equals the Gaussian log-likelihood maximised over
     one variance, on random tensors;
   - with a fixed decoder and predictor, appending dimensions that hold only
     fresh noise leaves the expected value unchanged within sampling error.

   Done when: the checks pass in a scheduler job. Gate U.

**Part B. First training runs (`vec`, `core`; CPU). Gate V.**

3. Card 0001. beta in (0.1, 1, 10), `CONTEXT` in (noise-free, sampled), d = 16,
   three seeds: 18 runs, fitted variance. Read LEAK, COVER, usage, and forecast
   quality at 1, 5 and 10 steps. Design-side predictions: COVER >= 0.9 at every
   beta; LEAK <= 0.1 at every beta by the end of training, reached earlier at
   larger beta; no dimension in use that follows the dot; with the sampled
   context, worse forecasts of the pusher at every horizon (rows F7 and F8 of
   the earlier campaign: 8 percent of PushT goals with independent noise in the
   context, 87 with correlated noise).
4. Card 0002, the claim on size. One value of beta, d in (8, 16, 32), three
   seeds each, beside `sigreg`, `vfloor` and `odec` from the bench's reference
   tables. Gate V is this card.

   Done when: Gate V holds, or the budget of Part B is spent and the report says
   which prediction failed and what the diagnosis is.

   The conversion of a base (common document, Section 5.8; this arm's
   candidates are in Section 4.5) may start at any time and does not wait for a
   gate: write its entry in `PROPOSALS.md` before the first run on that base.

**Part C. Pixels, the ladder, the scenarios of part B and the two decoders (`pix`; CPU, or one GPU per run if approved). Gates P and L.**

5. Card 0003. `pix`-`core`, d in (16, 32, 64), three seeds, fitted variance.
   Gate P.
6. Card 0004, the ladder on `pix`-`ladder`, d = 32, fixed `TAU` with beta in
   (0.3, 1, 3, 10), and the fitted variance with beta in (1, 10, 100, 1,000).
   For Gate L this arm must drop the switch that is pure noise and keep the most
   predictable switch at every beta. Record at which beta each other switch is
   lost, and compare the fixed-`TAU` runs with the rule of 4.2 evaluated from
   the world card (residual given a sample). Send the comparison to the theory
   session.
7. Card 0005, the scenario this variant is predicted to fail. `pix`-`small`,
   d = 32: with fixed `TAU` chosen from the world card so that
   (V_c - V_c^res) / (2 `TAU`^2) < beta * H_c^inn for the single-pixel switch at
   beta = 1, and with the fitted variance at beta in (1, 10, 100). Predicted by
   the theory: with fixed `TAU` the switch is dropped, where arms 1 and 2 keep
   it. Design-side prediction: with the fitted variance it is kept. Also the
   pusher drawn as 1 pixel (a small but predictable object): kept by both
   families.
8. Card 0006, the scenario this variant is predicted to win. `rich` in both
   worlds, d = 32, beta = 1, fitted variance: all 16 switches kept, where arm 1
   loses some.
9. Card 0007, the comparison of the two decoders (part B of the paper; the
   theory document, Propositions 4.3 and 4.4). On `pix`-`dotgrid`, for every
   `DOT_SIZE` in (1, 2, 3, 4, 6, 8) and `K_DOT` in (4, 16, 64, 256), d = 32,
   two seeds:
   - variant V4 (`odec`): the decoder on the frame's own representation, with
     fixed `TAU` chosen so that the predicted threshold crosses the grid. The
     dot is excluded iff

         beta  >  n Delta^2 rho_K / (2 `TAU`^2),      rho_K = 0.607, 0.345, 0.238, 0.180  for  K = 4, 16, 64, 256,

     with n Delta^2 the squared pixel distance between a frame with the dot and
     the frame without it (3 times the number of pixels for a white dot on
     black). With beta = 1 and `TAU` near 2 the threshold lies between sizes 3
     and 4 at K = 64. The world card gives the value for every cell, computed
     from the images as drawn, because at the larger sizes the places overlap
     (common document, Section 8.1);
   - this arm with the same decoder and the same `TAU`.

   Arms 1 and 2 draw the same map for themselves (their Part D); the design
   side puts the maps together. Result: one map per row of the dot's probe score
   through the noise over the grid, with the predicted threshold drawn on the
   map of V4. Predicted: V4 holds the dot in the cells above the threshold and
   drops it below; this arm drops it everywhere. Add the flicker patch, whose
   threshold for V4 is ||d||^2 / (4 `TAU`^2): held by V4 at every size above a
   few pixels, dropped by this arm.
9a. Card 0007a, the range of beta on which each decoder is right (the theory
   document, Proposition 4.6). On `pix`-`small`, d = 32, fixed `TAU` = 1, two
   seeds, V4 and this arm at beta in (0.05, 0.1, 0.25, 0.5, 1, 2, 4). The world
   card gives the two ends for V4: the threshold of the dot (side 2 at 64
   places: about 1.4) and the largest beta that still keeps the single-pixel
   switch (about 0.75). Predicted for V4: no beta is right, because below 1.4
   the dot is held and above 0.75 the switch is dropped. Predicted for this
   arm: right for every beta below the card's upper end for the switch
   (between about 0.15 and 0.27, depending on what the decoder is shown), and
   wrong above it only by dropping the switch, never by holding the dot. The
   upper ends come from the rule for whole components; a switch that is held in
   part is reported as partial.

   Done when: Gates P and L hold, and cards 0005 to 0007a are read.

**Part D. PushT, clean frames (GPU; needs the approved limit). Gate B1.**

PushT is the first benchmark by default (common document, Section 8.4). If the
project lead changes it, Parts D and E apply to the new one.

10. Read first, and note in `PROPOSALS.md` what applies to this loss and what
    does not: the project's earlier models whose pixel generator read forecasts,
    `as_jepa_lewm/forecast_scored.py` and the rollout arm in
    `as_jepa_lewm/robust.py`, the round-2 specification
    (`docs/lingjing/as-jepa-round2-spec.md`), and the campaign record
    (`experiments/lingjing_fullspec_20261102/CLOSEOUT_20261103.md` on branch
    `consolidate/20261121`). Recorded there on this pipeline: 87.33 and 83.00
    percent for the forecast model against 90.89 and 87.33 for the public
    baseline (primary and fresh planning seeds); 94 percent at 3 epochs for the
    arm that decoded noise-free rollouts; 22 percent when noise was added at
    every rollout step. Their generator was a 35-million-parameter diffusion
    transformer that also received an earlier raw frame and took 0.97 seconds
    per update; none of that is used here.
11. Port: the bench's PushT harness with this arm's loss (the public baseline's
    encoder, projector and predictor, with the variance head added) and a
    decoder of five transposed-convolution stages from the representation to
    `DEC_RES`. Card 0008 measures seconds per update against the baselines and
    fixes `DEC_RES` (full resolution unless the cost more than doubles).
12. Card 0009. Development runs at `EPOCHS_DEV` for beta in (1, 10, 100) with
    the context chosen in Part B, and one run with the other context as a check,
    scored on the development planning seeds. Then the chosen setting at
    `EPOCHS_PUBLISHED` with three training seeds, scored once on the reporting
    planning seeds: the established planning protocol, the true-state probes,
    usage, the pusher's score through the noise.

    Done when: Gate B1 holds, or its budget is spent.

**Part E. Overlays and sizes on PushT (GPU). Gate B2.**

13. Card 0010. The chosen setting at `EPOCHS_B2`, three seeds each: on clean
    frames at `D_BASE` and at 2 and 4 times `D_BASE`, with the `dot` overlay
    and with the `flicker` overlay. Beside each number: the bench's `sigreg`,
    `vfloor` and `odec` under the same condition. `odec` is the comparison that
    matters most here: the same decoder, placed on the frame's own
    representation. On clean frames the theory expects `odec` to do as well as
    this arm (the regime of little noise); under the overlays it expects `odec`
    to hold the noise.
13a. Card 0010a, the size of the noise on the benchmark (the benchmark form of
    Proposition 4.3; added on 2026-12-07). The `dot` overlay at radius 2, 4 and
    8 percent of the image side, so that its area grows as 1 : 4 : 16. All runs
    at `EPOCHS_B2` unless said otherwise; the runs at 4 percent exist from card
    0010 and from the bench.
    - This arm at its chosen setting, at 2 and 8 percent, two seeds each.
    - `odec` at the setting the bench chose for it on clean frames, at 2 and 8
      percent, two seeds each.
    - `odec` with a larger beta. On the 2 percent dot, beta at 10 and 100 times
      that setting, one seed each at `EPOCHS_DEV`, read by the probes only, to
      find the smallest of the three values at which the dot's probe score
      through the noise is 0.1 or less. Then that beta at 4 and 8 percent, two
      seeds each.

    Predicted. This arm: LEAK <= 0.1 and planning within 5 points of its clean
    result at all three sizes. `odec` at its clean setting: the dot is held at
    every size, and planning falls as the dot grows. `odec` with the larger
    beta: the beta that removes the small dot does not remove the dot of 16
    times the area, because the threshold grows with the area; and at a beta
    that removes the largest dot the pusher's probe score falls. That last
    sentence is the theory's prediction for real frames, not a result. If none
    of the three values removes even the smallest dot without losing the true
    state, report that and end the series there. About 45 GPU-hours, inside
    this arm's tranche.

    Done when: Gate B2 holds, or its budget is spent. Card 0010a is read
    whether or not the gate holds.

**Part F. TwoRoom and Cube (GPU). Gate B3.**

14. Card 0011. TwoRoom with the door redrawn per recording, where the earlier
    models left the representation unused: first check usage and the probe of
    the agent's position, then planning. Then Cube.

**Part G. Standing list (after B3, or while waiting for a harness).**

15. In this order, each as a card: forecasts several steps ahead decoded as well
    (`K_FORE` in (1, 3, 5), one horizon sampled per window so that the cost does
    not grow), read by forecast quality at 5 and 10 steps and by planning; the
    ablations that remove the rate, the scale term, and the posterior noise, on
    `pix`-`core`; a control that feeds the decoder an earlier raw frame as well,
    on `pix`-`core`, to reproduce on purpose the unused representation of the
    earlier models; the decoder given the transition prior's mean and variance
    with a sampled context, against the default (the smaller residual of 4.2);
    the `jitter` world with `H_CTX` in (1, 3, 8); the `collector` world if the
    bench has built it (it is optional); a decoder trained afterwards on the frozen
    representation of arm 1 or arm 2, with no gradient into their encoder, as
    the generator for the paper's figures.

## 7. The search programme: what to try when a step fails

Each entry carries its kind in brackets (common document, Section 5.7: F3 and
F4 are free; F1, F2 and F5 need an entry in
`arms/experiments/forecast-decoder/PROPOSALS.md` with a justification and a
check with and without). Take them in order within a row. The arm may add
responses of its own under the same rule, including techniques of published
generative world models.

| Failure seen | Responses, in order |
|---|---|
| R1. The representation is not used (usage below 1 everywhere, COVER near the floor) | Run the unit check of step 2 first: a decoder that sees the frame makes the representation unnecessary. (F4) a smaller beta. Check that the context is the noise-free one. (F4) a larger learning rate for the predictor than for the encoder, at most 5 times. (F5) Clipping the KL from below at k nats per frame, the device of generative world models against an unused representation, with k below the rate of the true state on the world card or lowered to 0 by the end of training (common document, Section 5.7). |
| R2. LEAK above 0.1 at the end of training | Is it still falling? Train longer or raise beta tenfold. Is the dot held above the noise or only in m_t below it? A dot that stays readable through the noise at beta = 100 with a converged run is a result for the theory session: report it with the run, after the unit check of step 2. |
| R3. A small true-state object is lost | (F2) the fitted variance, if `TAU` was fixed. (F4) a smaller beta. (F2) one fitted variance per image region of 8 by 8 pixels in place of one for the image, which pays each region by its own error; write the likelihood into PROPOSALS first. (F4) `DEC_RES` at full resolution. |
| R4. Planning below parity with good probes | The planner's cost: squared distance between the rolled mean and the goal's encoder mean, against the negative log-likelihood of the goal's representation under the rolled prior. Then a larger beta (a leaner representation). Then the predictor fitted further on fixed representations with rollouts of 2 to 5 steps, the encoder untouched. |
| R5. Rollouts contract or leave the encoder's distribution | Check that the context is the noise-free one. (F3) `K_FORE` above 1 from the standing list. Never noise added at every rollout step. |
| R6. Too slow | (F4) decode a random half of the scored frames per update, which leaves the expected gradient unchanged. (F4) `DEC_RES` at half resolution, with the small-object check of step 7 repeated. |

Not in a reported model of this arm (common document, Sections 5.6 and 5.7): any
path from a raw frame or from the frame's own representation into the decoder
(T2; that model is V4, the comparison); an encoder that reads more than one
frame, or noise correlated across frames (T1); an EMA target, or a pretrained
decoder or perceptual network, on the simulation track (the project's standing
rules); weights on the loss by action probabilities (decision of 2026-12-07).
A variance floor, a normalised representation, clipping the KL and the other
techniques of published generative world models are admitted with a
justification and a check with and without (F5).

## 8. Limits

Those of the common document, Section 11, with this arm's share. Stop and report
when a part's budget is spent. A synthetic gate's budget is its effort limit (common document, Section 10): when it is reached the gate is closed and reported, and the arm goes on.

## 9. Risks and responses

- *The arm is read as a video-prediction model with a loss on representations.*
  What answers this is evidence: LEAK under overlays where `odec`, the same
  decoder on the frame's own representation, keeps the noise, and the maps of
  step 9 with their predicted boundary. Report those two with every benchmark
  number.
- *The scenario this variant is predicted to fail (`small` with a fixed pixel
  variance) does not fail.* Check the world card's value of `TAU` first; then
  report the measured score and the card's quantities to the theory session. Do
  not tune the world until it fails.
- *It works and the arms without a decoder do not, or the reverse.* Both are
  findings. This arm reports its own gates; the comparison across arms is made
  by the design side.
- *A result contradicts a statement of the theory.* Report it as it is, with the
  run; look for the cause in the implementation first, the unit check of step 2
  before anything else; do not reword the statement.

## 10. What to report

As Section 12 of the common document: one report per gate, in the report form,
with the direction's record and the manuscript's experiment items updated first.
Every report gives the highest gate passed, LEAK and COVER there, the pusher's
score through the noise, LEAK against training time for one run, this arm's row
of the scenario table as far as it is filled, and the GPU-hours used against the
limit. The maps of step 9 are reported once, when they exist, and sent to the
theory session through the frontier log.

## 11. Starter prompt

> Carry out `docs/lingjing/handoff/2026-12-06-arms-03-generative-forecast-decoder.md`
> in `~/code/SPT-JEPA`, after reading
> `docs/lingjing/handoff/2026-12-06-arms-00-common-foundation-and-test-bench.md`
> (both on the main checkout). The decisions in their "decided" sections are
> settled. Claim the frontier direction `arm-forecast-decoder`, work in the
> worktree and on the branch the plan names, and take the parts in order: A, B,
> C on CPU, then D to F once a GPU limit is approved, then the standing list G.
> A synthetic gate that is not passed within its effort limit is closed and
> reported and does not hold the benchmark parts up. Set your standing goal to
> the goal of Section 1 and keep working through the gates without waiting
> between them. Ask the project lead only about the open
> items of the common document's Section 3 or before crossing a limit. Write
> each card's predictions before launching, commit each verified step locally,
> push nothing, and report at each gate as Section 10 says.
