# Arm 2 (variant V2): no pixel decoder, the Gaussian closed form of the information term

Hand-off document 2 of 4, written 2026-12-06, revised the same night with the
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

with R the value of I(x_t; s_t) for a Gaussian representation of the same
covariance, that climbs the ladder of gates of the common document (Section 10)
to its end and fills its row of the scenario table (common document, Section
5.4).

In words: the arm rewards the encoder means for spreading in every direction,
with the spread counted in units of the posterior noise and with diminishing
returns, and charges, at a tuned weight, everything a representation takes
from its frame that the past did not already supply. It is the variance-floor
family of the content-and-geometry paper made into one objective: the floor
becomes a log-determinant measured through the noise, and it is traded against
a likelihood in the same unit, so that a direction with nothing predictable is
better left unused.

What the theory predicts for this variant (the theory document, Sections 4.5 and 4.6): no cap;
exact when the representations are jointly Gaussian; otherwise it keeps a
dimension by the correlation of its consecutive values, not by entropies. It
should do best on continuous content of large entropy (positions at fine
resolution, many objects), and differ from the exact rule on content that is
far from Gaussian.

**Measure of distance from the goal.** The highest gate passed; at that gate
LEAK and COVER; on benchmarks, planning success against `sigreg` and `vfloor`
from the bench; this arm's row of the scenario table. Two numbers specific to
this arm are reported with every result: the *redundancy* of the dimensions in
use (common document, Section 8.3) and the number of dimensions in use against
the number of true-state factors.

**Status.** Proposed plan. The arm was decided by the project lead on
2026-12-06; starting it and its GPU limit are open (common document, Section 3).
Nothing has been run.

## 2. Decided for this arm (closed)

- Everything in Section 2 of the common document.
- 2026-12-03, on the variance floor: it was put to the project lead as
  preferable "because it doesn't impose any specific distribution forms and
  permits more freedom to the representation"; the project lead asked whether
  "variance [is] reliable and the principal way to retain information while
  preserving the flexibility of representation". This arm is the experimental
  answer to that question, so its report says where the variance-based form is
  reliable and where it is not.
- 2026-12-07: an existing method may be the base of this arm. The project lead
  suggested "the reference paper from Ren et al.", the content-and-geometry
  paper, whose model is the bench's row `vfloor` (Section 4.5).
- 2026-12-06: the project lead reads the framework without a decoder as "two
  proposals: one is contrastive learning, and the other is variance-based".
  They are two ways of computing the same term of one objective.

## 3. Still open

Nothing beyond Section 3 of the common document.

## 4. The method of this arm

### 4.1 The information term

For the N frames of a batch that have a forecast, with encoder means m_j:

    C_hat = covariance of the m_j over the batch                    (d by d)
    R     = 0.5 * logdet( I + C_hat / SIGMA^2 )                      nats per frame
          = sum over eigenvalues l_k of C_hat of  0.5 ln(1 + l_k / SIGMA^2)

In words: each direction of the representation space is credited with the
information a Gaussian signal of that variance carries through noise of standard
deviation `SIGMA`. A direction whose variance is far below `SIGMA^2` earns
nothing; a direction ten times above the noise earns 2.3 nats; two directions
that carry the same signal are credited once, because the determinant sees their
correlation.

The loss is the skeleton of the common document, Section 6:

    loss = BETA * mean(rate) - R + mean(0.5 * ||m||^2)

Code sketch (the bench ships it as `arms/arms/losses/info_logdet.py`; this arm
owns that file on its branch):

    def info_logdet(m, sigma):
        # m: [N, d] encoder means of the scored frames
        c = torch.cov(m.T)
        eye = torch.eye(m.shape[1], device=m.device, dtype=m.dtype)
        return 0.5 * torch.logdet(eye + c / sigma ** 2)

### 4.2 What the theory says about this variant

- *It is an upper bound of the exact term.* Among all laws with a given
  covariance the Gaussian has the largest entropy, so

      0.5 logdet(I + Cov(m) / SIGMA^2)  >=  I(x_t; s_t),   with equality iff s_t is Gaussian.

  In words: the form can credit information that is not there. The rate,
  computed with a Gaussian transition prior, is an upper bound of the true rate.
  The loss is therefore neither a bound of the objective; it is the exact
  objective when the representations are jointly Gaussian (the theory document, Section 4.5).
- *Removal.* For a dimension that carries content nothing predicts, at standard
  deviation a, with u = a^2 / SIGMA^2 (the working record, Section 12.4 b):

      loss(a) - loss(0) = ((beta - 1) / 2) ln(1 + u) + a^2 / 2.

  This is positive for every a when beta > 1, whatever the shape of the
  content, because credit and charge are the same Gaussian quantity. This is
  the calculation for this form; in experiments beta is a hyperparameter, and
  the value at which the dot leaves is measured, not assumed.
- *The transition at beta = 1, a prediction with no free parameter.* For
  beta < 1 - SIGMA^2 the expression above is smallest at
  a^2 = (1 - beta) - SIGMA^2, so noise is held at that variance (0.49 at beta =
  0.5), and the share of its variance that a reader recovers through the
  posterior noise is

      LEAK(beta) = 1 - SIGMA^2 / (1 - beta)      for beta < 1 - SIGMA^2,      0 above.

  With `SIGMA` = 0.1: 0.98 at beta = 0.5, 0.90 at 0.9, 0.80 at 0.95, 0.50 at
  0.98, and 0 from 0.99 on. In words: below 1 the objective pays for noise, and
  the amount it keeps can be computed in advance. This arm has no cap on its
  information term, so it is the one that should reproduce this curve (step 4).
- *Keeping, by correlation.* For one number of the representation whose
  consecutive means have correlation r, with u = Var(m) / SIGMA^2, the number is
  kept iff the loss change is negative for some u:

      predictor reads sampled representations (the theory document, Section 4.5):
          (beta/2) ln( 1 + u - r^2 u^2 / (1 + u) ) - 0.5 ln(1 + u) + SIGMA^2 u / 2  <  0
      predictor reads encoder means (design side, 2026-12-06; not checked by the theory session):
          (beta/2) ln( 1 + u (1 - r^2) ) - 0.5 ln(1 + u) + SIGMA^2 u / 2  <  0,
          which holds for some u  iff  r^2 > (lambda + SIGMA^2) / (1 + lambda)

  In words: the form asks how much of a number's variance its past explains,
  where the exact rule asks how much of its entropy. For a binary switch with
  flip probability p, r = 1 - 2p. The limits on p, and the kept switches of the
  `ladder` world (flip probabilities 0.5, 0.40, 0.30, 0.20, 0.10, 0.02):

  | beta | 1.02 | 1.1 | 1.25 | 1.75 | 4 |
  |---|---|---|---|---|---|
  | exact rule: keep iff p below | 0.418 | 0.324 | 0.243 | 0.135 | 0.042 |
  | this form, sampled context: p below | 0.351 | 0.250 | 0.160 | 0.056 | 0.002 |
  | this form, noise-free context: p below | 0.414 | 0.342 | 0.272 | 0.170 | 0.066 |
  | switches kept: exact, sampled, noise-free | 5, 4, 5 | 4, 3, 4 | 3, 2, 3 | 2, 1, 2 | 1, 0, 1 |

  So with a sampled context this form is one switch behind the exact rule at
  every beta; in particular at beta = 1.1 it drops the switch that flips with
  probability 0.30, which the exact rule keeps. With the noise-free context,
  which is this plan's default, it follows the exact rule on this ladder. Both
  contexts are run in Part C, each against its own row.
- *What it cannot see.* A direction that is a function of other directions but
  uncorrelated with them, such as the square of the block's position, is
  credited as new content. It is predictable, so it is cheap, and spare
  dimensions can fill with such copies of true-state content. The kept *content*
  is still the true state and no noise; the number of dimensions in use then
  grows with d.
- *The local minimum at zero and the cost of a sampled context*: as for arm 1
  (its document, Section 4.3). They are properties of the rate, not of the
  information term.

### 4.3 A pitfall on record

The sample covariance of N points in d dimensions underestimates its small
eigenvalues when N is not much larger than d, and is singular for N <= d. The
gradient of the information term with respect to a direction is
1 / (2 (SIGMA^2 + l_k)): a direction whose variance is estimated as 0 is pushed
up about 100 times harder than one at unit variance. With too few frames per
update the representation can therefore inflate without limit. An earlier model
of this project without a decoder, with a Gaussian form of this kind, "ran away
in training" (record of 2026-11-25; the cause was not established). Rule: N at
least 8 d per update, or the running covariance of Section 7, entry R3. Log the
largest and smallest eigenvalue of C_hat and the root mean square of m at every
logging step, and stop a run whose root mean square exceeds 5.

### 4.4 Named constants of this arm

| Name | Default | Searched? | Reason |
|---|---|---|---|
| `N_COV` | 1,024 on synthetic worlds; at least 8 d | no, a rule | 4.3 |
| `CONTEXT` | encoder means without noise | yes: sampled representations | both are covered by the removal statement; the default removes the trap at zero and the noise that was fatal on PushT in the earlier models (common document, Section 6); the two have different keep rules (4.2); run both on the synthetic worlds |
| `PRIOR_COV` | diagonal | no; a response to failure R4 | the information term sees correlations between dimensions and a diagonal prior does not; the general form is a covariance that depends on the context |
| `BETA` | a hyperparameter | yes: a logarithmic grid, first values 0.1, 0.3, 1, 3, 10 | the common document, Sections 5.6 and 6; the cards below that name a value such as 1.1 do so because a prediction of the theory is stated at that value |

Everything else is the common skeleton.

### 4.5 Existing methods this arm may build on

The common document, Section 5.8, gives the rule. For this arm:

- *The content-and-geometry model* (Ren et al., arXiv 2611.35007; the project
  lead's suggestion). Its loss is a squared forecast error, a penalty when the
  standard deviation of a direction falls below 1 (weight 100), and a slowness
  term (weight 0.01). Read with the theory: the floor stands where the
  information term stands, and the squared error is a rate with a fixed
  variance and no posterior noise. Nothing ties the two weights to the price
  of noise, and the floor asks every direction to carry unit spread whatever
  the content. With more dimensions than the true state needs, a direction is
  then filled with a copy of predictable content or with noise. The
  modification the theory prescribes, in steps that can be run one at a time
  on that model:

      (1) add the posterior noise, and read the probes through it;
      (2) replace the squared error by the KL with a predicted variance;
      (3) lower the floor's weight below the bound of the common document's Section 5.7,
          or replace the floor by the log-determinant of 4.1;
      (4) tune the weight on the KL.

  Each step is one card, with the model before the step as the comparison. A
  faithful rebuild of the paper's model exists in the sparse-update repository
  (`~/code/sparse-update`; 84 percent of 300 goals under its own planner,
  `docs/research/diagnosis_20261128_results.md` there). Read that repository;
  do not edit it.
- *The public JEPA baseline* (LeWorldModel, the row `sigreg`): a squared
  forecast error plus a Gaussian regulariser on the representations at weight
  0.09. The regulariser is a term on the spread (common document, Section
  5.7), and the same four steps apply with the regulariser in the place of the
  floor. Its code is the harness of the bench, so it is the cheapest base to
  start from.

## 5. Known weaknesses and how each is seen

| Weakness | Where it comes from | Measurement that shows it |
|---|---|---|
| Copies of true-state content in spare dimensions | the determinant sees correlation only | redundancy above 0.9 for dimensions in use; the number of dimensions in use growing with d while LEAK and COVER stay the same |
| Content far from Gaussian is kept or dropped by correlation, not by entropy | 4.2 | the ladder against its three rows; a discrete factor written as a few far-apart values |
| Inflation with too few frames per update | 4.3 | smallest eigenvalue of C_hat at 0 while the root mean square of m grows |
| Collapse at the start | the trap at zero with a sampled context, while the predictor has not learned | usage of all dimensions below 1 in the first thousand updates |

## 6. The work, in order

Work in a worktree `.tmp/wt-arm-gaussian` on branch `lingjing/arm-gaussian`,
created from the bench's tag `bench-v1-synthetic` (later brought onto `bench-v1`
when the PushT harness is ready). Write your own predictions on each card before
launching.

**Part A. Implementation and unit checks (CPU, minutes). Gate U.**

1. Take over `arms/arms/losses/info_logdet.py` and add the eigenvalue logging
   of 4.3. The `CONTEXT` setting is part of the shared skeleton.
2. Unit checks in `arms/tests/test_info_logdet.py`:
   - for m ~ N(0, A) with a known A (diagonal and full), N = 20 d: the value is
     within 2 percent of 0.5 logdet(I + A / SIGMA^2);
   - two perfectly correlated dimensions are credited as one dimension of the
     summed variance;
   - adding dimensions with m = 0 leaves the value unchanged;
   - for N = d / 2 the value is below the true one and the gradient along an
     unsampled direction equals 1 / (2 SIGMA^2): the pitfall of 4.3 is
     reproduced on purpose and documented in the test;
   - for m taking the two values +1 and -1 the value is 2.3 nats while the
     contrastive estimate of arm 1 on a large sample is ln 2: the upper bound is
     reproduced on purpose.

   Done when: the checks pass in a scheduler job. Gate U.

**Part B. Which values of beta train (`vec`, `core`; CPU). Gate V.**

3. Card 0001. Fixed beta in (0.1, 0.3, 1, 3, 10), `CONTEXT` in (noise-free,
   sampled), d = 16, three seeds: 30 runs. Read LEAK, COVER, usage, and forecast
   quality at 1, 5 and 10 steps, each as a function of beta. Design-side
   expectations, to be tested and not required: the larger values train with
   the noise-free context; with the sampled context the largest may collapse
   and forecasts of the pusher are worse at every horizon, because its step is
   about the size of the noise. Report the range of beta on which LEAK <= 0.1
   and COVER >= 0.9 together.
4. Card 0002, optional: a finer grid of beta around the value at which the dot
   leaves in card 0001, the better context, d = 16, three seeds. Plot the dot's
   probe score through the noise against beta, with the calculated curve of 4.2
   (1 - SIGMA^2 / (1 - beta) below 1) drawn beside it for reference. This is a
   check of a calculation for the theory session, not a requirement: the
   experiments do not have to show a threshold at 1 (common document, Section
   5.6).
5. If no value of the grid gives LEAK <= 0.1 and COVER >= 0.9 together:
   Section 7, entry R1, then R2, within the gate's effort limit (common
   document, Section 10).
6. Card 0003, the claim on size. One value of beta, d in (8, 16, 32), three
   seeds each, beside `sigreg` and `vfloor` from the bench's reference tables.
   Record the number of dimensions in use and the redundancy at each d. Gate V
   is this card.
6a. Card 0003a, the four steps of Section 4.5 applied to the bench's `vfloor`
   on `vec`-`core` at d = 16 and 32, three seeds (optional; it does not count
   against the gate's effort limit). After each step: LEAK, COVER, usage, and
   forecast quality. Predicted by the reading of 4.5: the model as published
   keeps its forecast quality and fills every dimension; LEAK falls to 0.1 or
   less at step (3) or (4) and not before. If `vfloor` as published already has
   LEAK <= 0.1 at both sizes, that is a finding against the reading: report it.

   Done when: Gate V holds, or the budget of Part B is spent and the report says
   which prediction failed and what the diagnosis is.

   The conversion of a base (common document, Section 5.8; this arm's
   candidates are in Section 4.5) may start at any time and does not wait for a
   gate: write its entry in `PROPOSALS.md` before the first run on that base.

**Part C. The ladder of switches (`vec`, then `pix`, `ladder`; CPU). Gate L.**

7. Card 0004. beta in (1.02, 1.1, 1.25, 1.75, 4), both contexts, d = 32, three
   seeds, on `vec`-`ladder`. For each switch: kept, dropped or partial; the
   scale and the number of dimensions it is written in; the correlation r of its
   consecutive means as the model wrote it. Compare each context with its own
   row of the table in 4.2. The gate uses the row of the context chosen in
   Part B. The comparison that matters for the paper is the switch that flips
   with probability 0.30 at beta = 1.1: dropped with the sampled context, kept
   with the noise-free one, kept by arm 1.
8. Send the two measured staircases to the theory session through the frontier
   log, with the noise-free rule of 4.2, which it has not checked.

   Done when: Gate L holds on `vec`, or the deviation is measured and explained.

**Part D. Pixels and the scenarios of part B (`pix`; CPU, or one GPU per run if approved). Gate P.**

9. Card 0005. `pix`-`core`, d in (16, 32, 64), three seeds: Gate P. Then
   `pix`-`ladder` at d = 32 for Gate L on pixels.
10. Card 0006, redundancy. At d = 64 on `pix`-`core`: how many dimensions are
    in use, the redundancy of each, and whether forecast quality at 5 and 10
    steps differs from d = 16. If dimensions in use exceed three times the
    number of true-state factors, try Section 7, entry R4, and report both.
11. Card 0007, the scenario this variant is predicted to win. `rich` in both
    worlds, d = 32, beta = 1.1, three seeds: how many of the 16 switches are
    kept. Predicted: all 16, where arm 1 loses some. A persistent switch has
    correlation 0.96, far above the limit.
12. Card 0008, the other scenarios. `pix`-`small`, d = 32, beta = 1.1: the
    single-pixel switch (flip probability 0.20, r = 0.6) should be kept with the
    noise-free context and, by the sampled-context rule, also kept (limit 0.250
    at beta = 1.1). `pix`-`dotgrid`, every cell, d = 32, two seeds: the dot's
    probe score through the noise in each cell, predicted below 0.1 in every
    cell; the flicker likewise.

    Done when: Gates P and L hold on `pix`, and cards 0007 and 0008 are read.

**Part E. PushT, clean frames (GPU; needs the approved limit). Gate B1.**

PushT is the first benchmark by default (common document, Section 8.4). If the
project lead changes it, Parts E and F apply to the new one.

13. Read first, and note in `PROPOSALS.md` what applies to this loss and what
    does not: the project's earlier model without a decoder that used a
    log-determinant, `as_jepa_lewm/decoder_free.py` (the determinant of changes
    of the representation relative to an anchor frame's, with the rate as
    squared error), its design notes under `docs/lingjing/decoder-free/` on
    branch `lingjing/decoder-free-as-jepa`, and the record of that campaign
    (`experiments/lingjing_fullspec_20261102/CLOSEOUT_20261103.md` on branch
    `consolidate/20261121`: 62 recipes without a decoder on PushT, none passed
    its screen; through the noise the pusher's position was read with R^2
    between 0.0001 and 0.15, while the estimated information stayed near 1.7 to
    1.9 nats). That campaign is the main empirical warning for this arm: an
    objective that rewarded information did not by itself hold the content the
    task needs. What is different here: no anchor frame, the determinant of the
    encoder means themselves, a rate with a predicted variance, a tuned weight
    on it, a noise-free context, the rule of 4.3, and known-answer tests passed
    first.
14. Port: the bench's PushT harness with this arm's loss (the public baseline's
    encoder, projector and predictor, with the variance head added). A base
    batch gives about 500 encoder means for 192 dimensions, fewer than 8 d: use
    the running covariance of Section 7, entry R3, from the first run, and check
    it once against a fresh batch of 8 d frames. Card 0009 fixes this by runs of
    2,000 updates, read by the eigenvalues, the root mean square of m and usage.
15. Card 0010. Development runs at `EPOCHS_DEV` for beta in (1.1, 1.5) with the
    context chosen in Part B, and one run with the other context as a check,
    scored on the development planning seeds. Then the chosen setting at
    `EPOCHS_PUBLISHED` with three training seeds, scored once on the reporting
    planning seeds: the established planning protocol, the true-state probes,
    usage, redundancy.

    Done when: Gate B1 holds, or its budget is spent.

**Part F. Overlays and sizes on PushT (GPU). Gate B2.**

16. Card 0011. The chosen setting at `EPOCHS_B2`, three seeds each: on clean
    frames at `D_BASE` and at 2 and 4 times `D_BASE`, with the `dot` overlay
    and with the `flicker` overlay; and with the `dot` overlay at the largest
    radius of the size series (8 percent of the image side), two seeds, where
    the prediction is the same as at 4 percent. Beside each number, the bench's
    `sigreg`, `vfloor` and `odec` under the same condition. The comparison with
    `vfloor` is the one closest to this arm: same family, with and without the
    trade.

    Done when: Gate B2 holds, or its budget is spent.

**Part G. TwoRoom and Cube (GPU). Gate B3.**

17. Card 0012. As the bench's harness for these two becomes available: TwoRoom
    with the door redrawn per recording, then Cube.

**Part H. Standing list (after B3, or while waiting for a harness).**

18. In this order, each as a card: the ablations that remove one term of the
    loss at a time and the one that removes the posterior noise, on `pix`-`core`
    (the four predicted failures of the notation note, Section 3.6); the
    diagonal version of the information term (the sum over dimensions of
    0.5 ln(1 + variance / SIGMA^2)), which should credit correlated copies and
    so show why the determinant is needed; a version of `core` with four blocks,
    the continuous content of large entropy this variant is predicted to be best
    on, beside arm 1; the `jitter` world with `H_CTX` in (1, 3, 8); the
    `collector` world if the bench has built it (it is optional); a learned posterior variance
    per dimension.

## 7. The search programme: what to try when a step fails

Each entry carries its kind in brackets (common document, Section 5.7: F3 and
F4 are free; F1, F2 and F5 need an entry in
`arms/experiments/gaussian/PROPOSALS.md` with a justification and a check with
and without). Take them in order within a row. The arm may add responses of its
own under the same rule, including techniques of published methods.

| Failure seen | Responses, in order |
|---|---|
| R1. Collapse at the values of beta that drop the dot | Check that the context is the noise-free one. (F4) a larger learning rate for the predictor than for the encoder, at most 5 times. (F4) more context, `H_CTX` up to 8. |
| R2. Still collapses | (F4, documented fallback) beta raised linearly from 0.5 to its final value over the first tenth of training, then held; report with and without it. The maximisers at the final beta do not depend on the schedule (the working record, Section 12.4 b). (F5) Clipping the KL from below at k nats per frame, with k below the rate of the true state on the world card or lowered to 0 by the end of training; (F5) a variance floor beside the log-determinant, with a weight below the bound of the common document's Section 5.7. Both are devices of published methods against collapse; the theory says when each is safe. |
| R3. Inflation, or too few frames per update for the covariance | (F4) more frames per update, to 8 d. (F1) a running covariance: C_run = (1 - k) * C_run_without_gradient + k * C_hat, with k = N / (8 d) at most 1, and the information term computed from C_run; the gradient reaches the encoder through C_hat only. This is an estimate of a statistic, not a target: no parameter is averaged and nothing is predicted from it. Check it once against a fresh batch of 8 d frames (agreement within 5 percent of the value). Published relative: CorInfoMax. |
| R4. Copies of true-state content fill spare dimensions and hurt forecasts or planning | (F2) a transition prior with a low-rank plus diagonal covariance, so that the rate also sees correlations. (F1) the information term computed on the encoder means and on a fixed set of random nonlinear features of them (random Fourier features at bandwidth `SIGMA`), which tightens the upper bound; write the derivation into PROPOSALS first. If neither helps, report the copies as a measured property of this form; they do not break the claims of part A. |
| R5. LEAK above 0.1 at the chosen beta | Check the positive control and the reader first. Then whether the noise is held above the noise level or only in m_t below it. A dot readable through the noise at beta = 1.5 with a trained predictor contradicts the calculation of 4.2: report it to the theory session with the run. |
| R6. COVER below 0.9 for one factor | Which factor, and at what scale is it written? A factor fixed per recording needs recordings to differ within a batch; a moving factor needs enough frames per recording; the block needs contact in the data. A discrete factor with low correlation between consecutive values is dropped by this form's rule: check 4.2 before treating it as a failure. |
| R7. Planning below parity with good probes | The planner's cost: squared distance between the rolled mean and the goal's encoder mean, against the negative log-likelihood of the goal's representation under the rolled prior. Then the predictor fitted further on fixed representations with rollouts of 2 to 5 steps, the encoder untouched. Never noise added at every rollout step. |

Not in a reported model of this arm (common document, Sections 5.6 and 5.7): an
encoder that reads more than one frame, or noise correlated across frames (T1);
anything computed from a frame in the forecast of that frame (T2); an EMA target or pretrained weights on the simulation track
(the project's standing rules); weights on the loss by action probabilities
(decision of 2026-12-07).

## 8. Limits

Those of the common document, Section 11, with this arm's share. Stop and report
when a part's budget is spent. A synthetic gate's budget is its effort limit (common document, Section 10): when it is reached the gate is closed and reported, and the arm goes on.

## 9. Risks and responses

- *The arm matches `vfloor` everywhere and shows no difference under overlays or
  sizes.* That is a finding. Report the two side by side with LEAK, COVER and
  usage; the transition of step 4 is then the evidence that the trade does what
  the calculation says, and the report says plainly that the baselines also
  pass.
- *The ladder or the transition deviates from the calculation.* Measure the
  scale, the number of dimensions and the correlation before explaining. A
  consistent shift is a finding about this form for the theory session.
- *With the default context this variant and arm 1 keep the same switches.*
  Then the scenario that separates them in part B is the one with the sampled
  context (step 7), and the report says so. Do not switch the default to make
  the difference appear.
- *A result contradicts a statement of the theory.* Report it as it is, with the
  run; look for the cause in the implementation first; do not reword the
  statement.

## 10. What to report

As Section 12 of the common document: one report per gate, in the report form,
with the direction's record and the manuscript's experiment items updated first.
Every report gives the highest gate passed, LEAK and COVER there, the number of
dimensions in use, the redundancy, this arm's row of the scenario table as far
as it is filled, and the GPU-hours used against the limit.

## 11. Starter prompt

> Carry out `docs/lingjing/handoff/2026-12-06-arms-02-decoder-free-gaussian.md`
> in `~/code/SPT-JEPA`, after reading
> `docs/lingjing/handoff/2026-12-06-arms-00-common-foundation-and-test-bench.md`
> (both on the main checkout). The decisions in their "decided" sections are
> settled. Claim the frontier direction `arm-gaussian`, work in the worktree and
> on the branch the plan names, and take the parts in order: A, B, C, D on CPU,
> then E to G once a GPU limit is approved, then the standing list H.
> A synthetic gate that is not passed within its effort limit is closed and
> reported and does not hold the benchmark parts up. Set your
> standing goal to the goal of Section 1 and keep working through the gates
> without waiting between them. Ask the project lead only about the open items
> of the common document's Section 3 or before crossing a limit. Write each
> card's predictions before launching, commit each verified step locally, push
> nothing, and report at each gate as Section 10 says.
