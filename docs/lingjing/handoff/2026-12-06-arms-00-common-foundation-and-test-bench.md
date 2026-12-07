# The three empirical arms: what they share (the theory to implement and the common measurements)

Hand-off document 0 of 4, written 2026-12-06, revised the same night after the
project lead fixed the terms and the paper's order, and revised on 2026-12-07
after the project lead's guidance of that day (Section 2: the data regimes of
the variants, synthetic tests, how freely the implementation is chosen,
building on existing methods, the choice of benchmark) and the theory
session's full documentation, and once more that day after the project lead's
second message (an existing method is converted, never wrapped; who carries
the work). The other three are the plans of the arms themselves:

- `2026-12-06-arms-01-decoder-free-contrastive.md`
- `2026-12-06-arms-02-decoder-free-gaussian.md`
- `2026-12-06-arms-03-generative-forecast-decoder.md`

Every arm session reads this document first. Its Part 0 (Section 9) is carried
out once, by the session that builds the test bench, before the arms start.

Who carries the work. Since 2026-12-07 the benchmark work is carried by two of
the collaborator's shared sessions, and the simulated worlds with the theory
tests by one session on the project's own cluster; the third shared session
and two of the five shared machines went to the project's evaluation line that
day. Four further documents say who does what:
`2026-12-07-shared-sessions-00-coordination.md`, one plan per shared session
(`2026-12-07-shared-sessions-A-...`, `-B-...`), and
`2026-12-07-own-cluster-S-simulated-worlds-and-theory-tests.md`. Where they
differ from this document on order, mechanics, limits or reporting, they hold;
this document and the three arm documents remain the reference for the theory,
the rules, the skeleton, the measurements and each variant's method.

What this document is. The foundation of the arms is the theory (Section 1
names the document that holds it), and each arm is one form of that theory.
This document is not a second foundation. It holds the two things that would
otherwise be repeated in every arm's plan: the theory in the form an arm
implements (Section 5), and the measuring setup the arms share, built once so
that the three are measured in the same way (Sections 7 to 9).

An "arm" is one variant of the training objective together with the session
that carries it. The theory documents call the variants V1 to V4:

| Variant | Arm | Information term of the objective |
|---|---|---|
| V1 | arm 1 | a contrastive estimate, without a pixel decoder |
| V2 | arm 2 | the Gaussian closed form (variance-based), without a pixel decoder |
| V3 | arm 3 | a pixel decoder shown only the predictor's forecast (the generative variant) |
| V4 | none; a comparison run by the bench and by arm 3 | a pixel decoder on the frame's own representation |

## 1. Goal, measure, status

**Goal.** The paper has three parts, as the project lead set them on 2026-12-06
and 2026-12-07: (A) the world-modelling objective of a JEPA, formalised, with
its identification theory; (B) the variants of the objective, each understood
theoretically, with the data regime in which each is favoured; (C) evidence
that all variants work, which supports A, and that each is favoured in a
different regime, which supports B. The arms produce part C for three variants:

1. *All variants work.* The representation of a frame keeps everything the frame
   says about the true state and none of the frame's own noise, whatever form
   that noise has; and the kept content is the same whether the representation
   has 8 dimensions or 64, once it is large enough to hold the scene.
2. *Each variant is favoured in a different data regime.* For each variant the
   theory names the kind of data on which it is right and another variant is
   not (Sections 5.3 and 5.4). The arms run those cases and report what
   happens, whichever way it goes.
3. *The theory improves existing methods* (the project lead's suggestion of
   2026-12-07, "maybe the main idea"; its wording as a claim is the project
   lead's to set). For a variant, a successful published method is taken as the
   base, the theory names its flaw, and the modification the theory prescribes
   is shown to cure it (Section 5.8).

The work has two tracks (project lead, 2026-12-07). *In simulation* the arms
train their own models from pixels, with no EMA target, no stop-gradient
target, no pretrained weights and no augmentation; this track carries the
theory. *On benchmarks* a variant may be the conversion of a published working
method (Section 5.8): the whole model is trained with the objective, it may
start from the method's released weights, and it is compared with the
unmodified method. A variant from scratch is used where it is better.

Running example used throughout: a pusher pushes a block while a dot is redrawn
at a random place in every frame. Pusher and block are the true state. The dot
is frame-specific noise. The first claim says the representation holds pusher
and block and nothing of the dot, at any size of the representation.

**Measure of distance from the goal.** The ladder of gates in Section 10. For
each arm: the highest gate passed, and at that gate the two indices LEAK and
COVER (Section 8.3) and, on the benchmarks, planning success against the
baselines run on the same bench; and the arm's row of the scenario table
(Section 5.4).

**Status.** The project lead decided on 2026-12-06 that the three arms run in
parallel and asked for these plans (Section 2). Starting the sessions and the
compute limits are not yet approved (Section 3). Nothing has been run.

**Design it implements.**
- The theory, complete, in the fixed terms and in the paper's order:
  `docs/lingjing/discussions/2026-12-07-theory-session-full-documentation.md`
  ("the theory document"). Every definition, statement and proof; its Section 5
  lists what the experiments would have to show, its Section 6 the standing and
  the nearest published work of each statement, its Section 10 maps its
  numbering to the working record. Start there. It is the foundation of every
  arm.
- A short version of the same:
  `docs/lingjing/discussions/2026-12-06-theory-overview-terms-objective-identification-variants.md`.
- The working record in which the results accumulated, in older terms (where it
  says "latent" it means the representation):
  `docs/lingjing/discussions/2026-12-06-theory-framework-sufficient-statistic-and-latent-model-identification.md`
  ("the working record"). Cited here only for items that are not in the theory
  document (its Sections 12.4 b and 12.5).
- Method design: `docs/lingjing/discussions/2026-12-06-method-design-and-implementation-under-the-formulation.md`
  ("the design note"), Sections 2 to 4 and 10 to 12, and
  `docs/lingjing/discussions/2026-12-06-training-objective-standard-notation-theory-and-implementations.md`
  ("the notation note"). Both were written before the terms were fixed: where
  they say "latent" they mean the representation, and where they say "state"
  for the model's output they mean the representation too.
- Nearest published methods: `frontier/records/literature/2026-12-06-H-nearest-prior-work-to-the-one-loss-method.md`.
- Released world models that could serve as a base (Section 5.8):
  `frontier/records/literature/2026-12-06-I-released-world-models-inventory.md`.

All paths are relative to the repository `~/code/SPT-JEPA`. The documents above
are uncommitted files of the main checkout (branch `lingjing/anchored-state-jepa`);
read them there.

## 2. What the project lead decided (closed; do not reopen)

- 2026-12-06: the paper's theory is built on the general case, in which a frame
  is a noisy observation of the true state and need not determine it; the case
  in which a frame determines the true state is a corollary.
- 2026-12-06: the paper's order is A, B, C as in Section 1. "Empirical evidence
  that they all work great (corroborating our main theory) and favor different
  scenarios (our variant related theories)".
- 2026-12-06: three empirical arms run in parallel as implementations of one
  objective: the decoder-free objective with a contrastive estimate, the
  decoder-free objective with a variance-based estimate, and a pixel decoder
  that reads only the forecast, "the generative implementation of our principled
  method". A decoder that reads the frame's own representation is a comparison,
  not an arm.
- 2026-12-06: beta "as a hyperparameter"; "in theory section perhaps we can
  define this as a constant and not necessarily nail it to 1.1". Never write the
  method as "beta = 1.1".
- 2026-12-06: the three kinds of sparsity (on the update, on the number of active
  elements, on interactions between components across time) are deferred until
  the result at the level of the whole true state exists. No arm adds a
  sparsity prior.
- 2026-12-06, terms ("Please be consistent with the terms, and they should be
  self-explanatory"): the *true state* z_t is the ground truth, never observed;
  the *representation* s_t is the model's output for a frame; the *target
  representation* tau_t is the part of a frame that bears on the true state,
  fixed by the world and computed by nobody; the rest of the frame is
  *frame-specific noise*; whoever chose the actions in the training data is the
  *data-collection policy*. "Latent", "hidden state" and "state" are not used
  for the model's output. Technical objects are called by their standard names
  (KL divergence, mutual information, entropy, posterior, transition prior,
  negative log-likelihood), and every mathematical statement is written both as
  a formula and in words.
- 2026-12-07, on the weights that would correct for a data-collection policy
  which reacted to frame-specific noise (the theory document, Proposition
  3.12): they stay in the theory and are not part of the method, with one
  synthetic test at most. No reported model is trained with them.
- 2026-12-07: "The synthetic data experiments are nice to have, and if they
  fail, we can skip them because we have real-world experiments in another
  session". How these plans apply it is the design side's reading (Section 3,
  item 4).
- 2026-12-07: the two generative approaches (V3 and V4) are compared, and the
  data regime in which each of the four variants is favoured is delineated:
  "these variants are optimal for different data regimes". The regime of the
  comparison variant is "not very practical", which is to show "why current
  models might fail". "The insight that the fourth method only works when the
  beta is dependent on the dot size is worth conveying in a general form" (now
  the theory document's Proposition 4.3).
- 2026-12-07, on theory and implementation: "We should not directly conflict
  with our theory", and otherwise "we should be flexible. Theory is only the
  guideline, and we should choose the empirical components as long as they can
  be justified by our theory. Minor empirical modifications and tactics should
  be freely chosen as long as they aid the performance". On a variance floor, a
  normalised representation and clipping the KL, which the first version of
  these plans did not allow without asking: "Why are you excluding this if they
  are theoretically justifiable even loosely under our theory? We can also
  admit these techniques if they are truly helpful". Sections 5.6 and 5.7 are
  written to this rule.
- 2026-12-07, on existing methods: "For each variant, we may adopt successful
  techniques from existing work and the point is that we improve them" with
  "our theoretically backed modifications"; the theory "also guides us to make
  the state of art method to be principled and performant" by curing its
  flaws. "This may be easier for real-world tasks if we build on top of these
  models. In simulation, we can train our own models for the theory
  justification." Offered as suggestions: arXiv 2610.10013 and "the reference
  paper from Ren et al." (Section 5.8).
- 2026-12-07, second message, on existing methods: "the ideal case is that we
  can turn related working method into our principled method and convert each
  into our own and show their clear performance gains. For each variant, you
  may attempt at various possibilities as the base method but it is not
  mandatory if you find our method from scratch would be superior". A head on
  frozen pretrained features, which the first revision of this document
  proposed for real-world tasks, is rejected: it "doesn't deliver much value
  for our message. And it goes against our initial motivations." Allowed: "You
  may add our components to existing models and even train from their weights
  as the initial points". So released weights may be a starting point of
  training, and the encoder is trained by the objective in every reported
  model.
- 2026-12-07, second message, on who does the work: the collaborator's three
  shared sessions and five machines, to be used as fully as possible, shared
  with the evaluation line of the project. The same day the project lead
  launched the evaluation line's plan on those sessions and machines "in
  coordination with the method branch"; the split the two lines agreed is in
  the coordination document, Section 6.
- 2026-12-07, third message, on the weight beta: "please don't set 1 as the
  theoretical arguments we must empirically verify", "treat it as a
  hyper-parameter to tune". The theory states what holds above a threshold;
  the experiments choose beta by performance, over a range that includes
  values below 1, and are not required to locate that threshold.
- 2026-12-07, on the benchmark: "PushT may not be mandatory - other benchmarks
  may be more favorable for method development and presentation to the
  community (it's just a suggestion). I agree with the design though" (the
  design being the baseline's own code and planning protocol).
- Standing rules of the project (October 2026 onward): no EMA or target network,
  no stop-gradient in the objective that shapes the encoder, no pretrained
  weights, no visual augmentation, no loss that predicts actions or rewards.
  Principled and simple designs; named constants; only the knobs that neither
  principle nor evidence can set are searched; schedules and special
  parametrisations only as documented fallbacks; the base code's own modules in
  preference to custom ones; published budgets in preference to config defaults.
  These rules bind the models the arms train themselves (the simulation track);
  how far they bind a model built on a released one is open (Section 3, item
  5). Where they meet the guidance of 2026-12-07 on flexibility, that guidance
  is the later word: a schedule or a special parametrisation that helps and
  can be justified is admitted (Section 5.7).
- 2026-12-01: a result that goes against a claim is reported as it is. The cause
  is looked for first in the implementation, the estimator, the data and the
  setup. Nobody but the project lead weakens, narrows or rewords a claim.
- 2026-11-26: every report says how far the work is from the goal.

## 3. Still open (only the project lead decides; the default applies if nothing is said)

1. **Start.** Settled on 2026-12-07: the project lead approved the plans of
   the coordination document for shared sessions A and B and for session S on
   the project's own cluster; a separate session launches them.
2. **Compute limits.** On the collaborator's machines the limit is the
   allocation of machines in the coordination document, not a number of
   GPU-hours. Section 11 applies only to work on the project's own cluster,
   where the method line submits no GPU job unless the project lead says so.
3. **Pushing.** Default: commit locally on the arm's branch after each verified
   step; push nothing.
4. **How far "nice to have" reaches.** The sentence of 2026-12-07 was said of
   the synthetic experiments, with "real-world experiments in another session"
   as the reason; the design side reads that session as the evaluation line's
   study on real robot data. Default (the design side's reading): the sentence
   covers every test on a synthetic world, so none of them holds an arm up
   (Section 10), while the unit checks of the code stay required. If the
   project lead meant only the test of the weights, Gates V and P become
   preconditions of the benchmark parts again.
5. **Pretrained weights.** Settled on 2026-12-07 (Section 2): a conversion may
   start from a method's released weights, and no reported model keeps a frozen
   pretrained encoder. The models an arm trains from scratch stay under the
   standing rules.
6. **The first benchmark.** Default: PushT, because its harness, its baseline
   numbers and its planning protocol exist on this cluster. It is not mandatory
   (Section 2). The bench session writes a proposal on the alternatives
   (Section 8.4); changing the first benchmark is the project lead's decision.
7. **Benchmarks beyond the first, TwoRoom and Cube.** Default: none until an
   arm passes Gate B2.

Settled since the first version: the comparison of the two decoders (V3 against
V4) is part of the paper's part B (decision of 2026-12-07, Section 2). It is
run by the generative arm and, as the row `odec`, by the bench.

Nothing else is asked of the project lead. Questions about the theory go to the
theory session through the frontier log (Section 12), not to the project lead.

## 4. Before starting

Read, in this order:

1. This document.
2. Your arm's document.
3. The theory document: Sections 1, 2, 3.1 to 3.3 and 3.6, and Sections 4 and
   5 in full. Then the design note, Sections 2 to 4 and 10 to 12.
4. `frontier/records/INDEX.md`, `frontier/records/GUIDANCE.md`, and your
   direction's record (Section 12 names the directions).
5. Literature note H (the nearest published methods and four cautions).

Rules that bind the work:

- The cluster's rules in the global instructions: nothing but editing, light
  inspection and job submission on a login node; every run through the
  scheduler; GPU jobs on `main` stay within 48 GPUs in total across all of this
  user's projects, running and pending together (check `squeue -u $USER` before
  every submission; other projects' jobs are in the same queue); never
  `--exclusive`; a CPU-only job on a GPU node requests zero GPUs; `lowprio` has
  no cap and can be preempted.
- `AGENTS.md` at the repository root governs the framework code under
  `runtime/` and `jobs/`. The arms do not touch that code and do not import it.
- Other sessions work in this repository at the same time: the theory session
  (documents under `docs/lingjing/discussions/`, the theory items of
  `frontier/MANUSCRIPT.md`), the evaluation session, and the other arms. Work
  only in your own worktree and branch (Section 9, step 1). Do not edit the
  documents named in Section 1 or another session's direction record.
- The frontier folder is the hand-off between sessions. Claim your direction,
  log as you go, record every launch with the helper's `run add`, and build
  before each report (the `frontier` skill).

## 5. The theory every arm implements

The theory document is the reference; this section repeats only what the
experiments use. Statements are given as a formula and in words, with their standing.

### 5.1 Terms

    frame                    x_t        what the camera recorded
    true state               z_t        the ground truth; never observed
    target representation    tau_t      everything in frame x_t that bears on the true state,
                                        and nothing else; fixed by the world, computed by nobody
    frame-specific noise     u_t        the rest of the frame (the dot)
    data-collection policy   pi         whoever chose the actions in the training data
    encoder's mean           m_t        m_t = e(x_t), d numbers
    representation           s_t        s_t = m_t + SIGMA * eps_t;  q(s_t | x_t) = N(m_t, SIGMA^2 I)
    predictor                p_theta    p_theta(s_t | C_t), the transition prior; C_t is the context:
                                        what the predictor is given of the past frames, and the past actions

In words: the true state is the scene itself and follows the dynamics. A frame
is a noisy observation of it: the noise has any law, may depend on the true
state, and the frame need not determine the true state. The representation is
computed from one frame only, with noise of fixed standard deviation added by
the model. The predictor's density is fitted; it is a forecast, not the
mechanism that produces the representation. The identification claim is

    s_t = h(tau_t)   for a one-to-one h.

With sharp frames and a dot, tau_t is the true state itself. With a blurred
block and a dot, tau_t is the blurred block: the most a single frame says.

Because the encoder acts on one frame with its own randomness,

    s_t independent of (all other frames, actions, representations) given x_t.      (E)

Every arm must keep property (E). It is what the theorems use. An encoder that
reads other frames, a posterior that reads the past, or noise that is correlated
across frames breaks it.

### 5.2 One objective, four variants

    J(q) = R(q) - beta * KL( q(s_t | x_t) || p_theta(s_t | C_t) )

    V1   R = contrastive estimate of I(x_t; s_t)                      (arm 1)
    V2   R = 0.5 logdet(I + Cov(m) / SIGMA^2), for I(x_t; s_t)        (arm 2)
    V3   R = E log p_phi(x_t | shat_t),  shat_t ~ p_theta( . | C_t)   (arm 3)
    V4   R = E log p_phi(x_t | s_t)                                   (comparison)

In words: the representation should tell as much as possible about its frame,
and pay beta for every nat that the predictor could not have forecast from the
context. The variants differ only in how the first part is computed. The KL is
an upper bound of the true rate I(s_t; x_t | C_t):

    E KL( q(s_t | x_t) || p_theta(s_t | C_t) )  =  I(s_t; x_t | C_t)  +  E KL( p(s_t | C_t) || p_theta(s_t | C_t) ),

so fitting theta only tightens it.

### 5.3 What the theory states

One statement for all variants (the theory document, Theorem 4.1). Let
q° be the encoder q applied after the frame-specific noise has been redrawn, and
kappa_R the most that R gains per nat of frame-specific noise held in the
representation. Then

    J(q°) - J(q)  >=  (beta - kappa_R) * I_q(s_t; x_t | tau_t).

In words: when beta is larger than what the information term pays for noise, a
maximiser's representation holds no frame-specific noise.

| Variant | kappa_R | Noise is excluded for |
|---|---|---|
| V1, V2 (exact term) | 1 | beta > 1 |
| V3 | 0 | every beta > 0, any decoder |
| V4, squared-error decoder with a fixed pixel variance sigma_x^2 | -D_n'(0) / (2 sigma_x^2), a property of the data | beta above that value only |

The threshold of V4 in general form (the theory document, Proposition 4.3;
proved for a squared-error decoder and noise that is independent of the
true-state content and drawn in pixels of its own). Let n_t be the image of the
noise and

    D_n(r) = min over codes c with I(c; n_t) <= r of  E || n_t - E[n_t | c] ||^2

its distortion-rate function. Then V4 holds noise for every
beta < -D_n'(0) / (2 sigma_x^2), and none above.

In words: -D_n'(0) is the squared pixel error that the first nat about the
noise saves. V4 excludes the noise exactly when beta exceeds that saving
divided by twice the decoder's pixel variance. So its threshold grows with the
size and the contrast of the noise, while for V1 and V2 it is 1 and for V3 it
is 0 on every data set. Three cases:

    a dot at one of K places, n Delta^2 the squared pixel distance      beta > n Delta^2 rho_K / (2 sigma_x^2)
      between a frame with the dot and the frame without it
    a region flickering between two images at distance ||d||            beta > ||d||^2 / (4 sigma_x^2)
    Gaussian pixel noise with covariance Sigma_n                        beta > lambda_max(Sigma_n) / sigma_x^2

    rho_K = max over posteriors p on the K places of  (sum_k p_k^2 - 1/K) / (ln K - H(p))   >=   (1 - 1/K) / ln K

A dot four times as large needs a beta four times as large. The theory session
gives rho_K = 0.1446 for K = 1,000 and 0.405 for K = 10. For the grid of the
bench the design side computed 0.607, 0.345, 0.238 and 0.180 for K = 4, 16, 64
and 256 (`.tmp/method-design-20261206/rho_k.py` on the main checkout): in every
case rho_K = (K - 2) / ((K - 1) ln(K - 1)) for K >= 3, reached by a posterior
with mass (K - 1) / K on one place. That closed form is not yet checked by the
theory session.

Standing of the statement for all variants: proved for encoders with
unrestricted noise of their own and for a data-collection policy that did not
react to frame-specific noise. For the encoder the arms use by default, a
Gaussian of fixed variance around a learned mean, it is proved only for noise
that is added to the mean (the theory document, Proposition 4.8). A probe of
the dot at chance therefore tests a conjecture, and a probe above chance is a
result for the theory session. The objective may carry any further term that
depends on the encoder only through the law of the representations and actions
(the theory document, Section 4.1), and the statement is unchanged by it; this
is what admits a term on the spread of the representations in principle
(Section 5.7).

What this means for the experiments. The table gives thresholds for the exact
terms. In experiments beta is a hyperparameter, tuned by performance on a range
that includes values below 1 (Section 5.6). With the estimates actually used
the price of noise need not be 1, and published methods without a decoder work
with far smaller weights. Where the tuned value falls is reported; it is not a
test the method has to pass.

What is kept (the theory document, Theorems 3.2 and 3.3 and Proposition 4.5):

- As beta falls to 1 the exact objective retains all of tau_t. Standing: a bound
  is proved for each beta when the predictor reads one step back.
- Keep rules, calculated in a simplified world of independent discrete
  components drawn in separate regions, each kept or dropped whole. H_c is a
  component's entropy, H_c^inn = H(c_t | c_{t-1}) the part the past does not
  predict, V_c its pixel variance, V_c^res what remains of V_c given what the
  decoder is shown:

      V1 (exact term)    keep c  iff  (H_c - H_c^inn) / H_c > lambda / (1 + lambda),  lambda = beta - 1,
                         while the kept entropy is below ln N
      V2                 keep a number by the correlation r of its consecutive means:  iff for some u,
                         (beta/2) ln(1 + u - r^2 u^2 / (1 + u)) - 0.5 ln(1 + u) + SIGMA^2 u / 2 < 0
                         (predictor reads sampled representations; u is the variance of the mean over SIGMA^2)
      V3                 keep c  iff  (V_c - V_c^res) / (2 sigma_x^2) > beta * H_c^inn
      V4                 keep c  iff  V_c / (2 sigma_x^2) > beta * H_c^inn

  In words: V1 keeps a component by how predictable it is, whatever its size in
  pixels, up to a total of ln N nats. V2 does the same with predictability
  measured as correlation, with no cap. V3 and V4 keep by pixels; V3 can never
  be paid for noise, V4 can. Standing: calculations, not theorems; the cap of V1
  and the rule of V2 are readings with a small computation behind them (the
  theory document, Section 4.5). For noise, the rule of V4 written here
  considers only codes that hold a component whole; with partial codes its
  threshold is that of Proposition 4.3 above, which is at least as large. The
  rule of V2 for a predictor that reads encoder means without noise is a
  design-side calculation not yet checked by the theory session (arm 2's
  document, Section 4.2).

The range of beta on which each variant is right (the theory document,
Proposition 4.6; a calculation in the simplified world). Call a variant right on
a world if some beta makes it keep every component of the true state and no
noise:

    V1, V2 (exact term)    1 < beta < min over true-state components of  H_c / H_c^inn                               never empty
    V3                     0 < beta < min over true-state components of  (V_c - V_c^res) / (2 sigma_x^2 H_c^inn)     never empty
    V4                     max over noise of  -D_n'(0) / (2 sigma_x^2)  <  beta  <  min over true-state components of  V_c / (2 sigma_x^2 H_c^inn)
                                                                                                                     empty for many worlds

In words: for the variants without a decoder and for the decoder on the
forecast, the lower end of the range is a constant of the method (1 and 0), so
some beta is right on every world. For the decoder on the frame's own
representation both ends depend on the data, and the range closes as soon as
one source of noise saves more pixel error per nat than one variable of the
true state has pixel variance per unpredicted nat. Every world on which V4 is
right is one on which V3 is right, and not the reverse.

The data regimes (same proposition):

| Data regime | Favoured | Why |
|---|---|---|
| frames with little noise: every source of noise saves less pixel error per nat than any true-state variable has per unpredicted nat | all four are right | the range of V4 is open; this is the only regime in which V4 is right, and it is that of clean simulators |
| heavy frame-specific noise; a true state that is large in pixels and predictable; or a generator of frames is wanted | V3 | threshold 0 whatever the noise; no estimate of information; V4 is wrong |
| heavy noise; a true state small in pixels or strongly random; content discrete or multi-modal, below ln N nats | V1 | its rule ignores pixels and assumes no shape; V3 needs a very small beta |
| heavy noise; a true state small in pixels; content continuous and of large entropy | V2 | no cap; exact for Gaussian content; V1 is capped at ln N |

Standing: the ranges are exact in the simplified world for encoders that keep
or drop whole components, with Proposition 4.3 for the lower end of V4. The
assignment of V1 and V2 to regimes rests on the readings above. That real video
lies outside the regime of V4 is a prediction of the theory document, not a
result.

About the data (the theory document, Section 3.6). For every data-collection
policy that read only recorded frames, a frame's noise cannot be forecast from
the past (Proposition 3.10), and a predictor on representations that hold
their targets is valid under new actions (Section 3.4). If the policy reacted
to frame-specific noise, the objective can prefer storing that noise
(Proposition 3.11, an exact example). Weights that divide out the probability
of each recorded action restore the guarantee on paper (Proposition 3.12). By
the decision of 2026-12-07 they stay in the theory: no reported model uses
them, and their one synthetic test is optional (Section 8.1, `collector`). The
bench's default data-collection policy does not react to frame-specific noise.

Claim on the size of the representation (design note; no theorem): a dimension
with nothing predictable has lower loss at m = 0 than at any other scale, so the
kept content does not change with d.

### 5.4 What the experiments have to show (part C of the paper)

For part A: every variant excludes the frame-specific noise and keeps the true
state, at every size of the representation. On the benchmark: Gates B1 and B2.
On the synthetic worlds: `core`, Gates V and P.

For part B: each data regime of Section 5.3, with the variant the theory
favours there beside one it does not. Where each regime is tested:

| Data regime | On the benchmark (PushT by default) | On the synthetic worlds |
|---|---|---|
| little noise | clean frames: the three arms and `odec` (V4) plan within 5 points of each other | `dotgrid`, the cells below the threshold of V4 |
| heavy frame-specific noise | the `dot` overlay at three sizes and the `flicker` overlay: V1 to V3 exclude the overlay and keep their planning success; `odec` holds it, and the beta that removes a dot from `odec` grows with the dot's area | `dotgrid`, the cells above the threshold; `core`; `small` for the range of V4 that is empty |
| content above ln N nats | PushT itself, whose true state is continuous: the estimate of V1 is predicted to saturate, V2 and V3 have no cap (a design-side reading) | `rich` |
| a true-state variable small in pixels and partly random | none: no benchmark of these plans isolates it | `small` |
| discrete components of graded predictability | none | `ladder` |

By the decision of 2026-12-07 the synthetic column is nice to have and the
benchmark column carries the evidence. The last two regimes have no benchmark
case, so they are left without evidence if their synthetic tests are skipped;
the design side tells the project lead when that happens.

The scenarios, one per prediction of the theory document's Section 5. Every arm
runs every scenario and reports its own row; the design side assembles the
table.

| Scenario | World (Section 8.1) | Predicted |
|---|---|---|
| true-state content above ln N nats | `rich` | V2 and V3 hold it; V1 loses content |
| binary components of graded predictability, one of them flipping with probability 0.30 | `ladder` | at beta = 1.1 V1 keeps the 0.30 component; V2 drops it when its predictor reads sampled representations, and (design-side calculation) keeps it when the predictor reads encoder means |
| a true-state variable small in pixels and partly random | `small` | V1 and V2 keep it; V3 with a fixed pixel variance drops it at the same beta; for V4 no beta is right (it holds the dot or drops the variable) |
| a large flickering region unrelated to the true state | `core`, `dotgrid` | V1, V2 and V3 exclude it; V4 keeps it |
| the dot's size and its number of places varied | `dotgrid` | V4 starts to hold the dot at beta = n Delta^2 rho_K / (2 sigma_x^2); V1 to V3 exclude it at every size |
| a data-collection policy that follows the noise in most steps | `collector` (optional) | without weights the noise it followed is stored, and the predictor errs under actions chosen independently of it; with the weights of Proposition 3.12, neither |

A scenario in which an arm's own variant is predicted to fail is still run by
that arm. A predicted failure that appears supports part B; one that does not
appear is reported to the theory session.

### 5.5 What is published (cite, never claim)

Every term of the losses is in print for models without a decoder (literature
note H): the evidence bound with a mutual-information term in place of
reconstruction (Dreamer's contrastive variant, CVRL, Contrastive Active
Inference), noisy encodings with a contrastive term and a likelihood of the next
representation (PC3, TPC), a learned-variance likelihood with a KL to N(0, I)
(VJEPA), both estimates of the information term (Poole et al. 2019; CorInfoMax
and coding-rate work), and the identity between the last two terms of the loss
and the KL of the representation's marginal to N(0, I) (InfoVAE; Var-JEPA;
JEDI). The identity behind V4 is textbook (Poole et al. 2019; Alemi et al. 2018;
Dreamer, Appendix B). What was not found: the complete loss in a model with no
decoder, reward, EMA or stop-gradient; the removal statement for frame-specific
noise of any form; the claim on the representation's size; a weight on the
likelihood term above the weight of the term that spreads the representations.
The arms are therefore judged by whether they show part C, not by the novelty of
a term. The standing and the nearest published work of every statement are
tabulated in the theory document, Section 6; cite from there.

Published practice on the weight. The nearest models without a decoder weight
the corresponding term at 0.01 to 0.1 and report collapse above. When the
predictor reads sampled representations, a representation whose mean is zero
everywhere is a local minimum of the loss for beta > 1 - SIGMA^2 (the working
record, Section 12.4 b). On the other side: the image method of arXiv
2610.10013 weights the KL that aligns its two views ten times its information
term at the end of a schedule, which has the form of beta = 10 in this
notation, with a categorical representation, and reports stable training up to
7 billion parameters (one automated reading of the paper, literature note K;
Section 5.8). Here beta is a hyperparameter (Section 5.6): the arms report
which values train and what the readers show across them.

### 5.6 What the theory fixes, and what the project's rules fix

By the project lead's rule of 2026-12-07 the theory is the guideline: nothing in
a reported model may conflict with it directly, and everything else is chosen
by what helps (Section 5.7). Two conditions are what the theorems use. A
change to one of them conflicts with the theory directly.

T1. *Each frame is encoded on its own.* The representation of a frame is
    computed from that frame alone, with randomness that is independent across
    frames (property (E)). An encoder that reads other frames, a posterior that
    reads the past, or noise correlated across frames breaks the removal
    statement.
T2. *Nothing computed from a frame reaches the forecast of that frame.* The
    predictor's context is made of other frames, their representations and the
    actions. For V3 the decoder of frame t is given only what the predictor
    produced for frame t: never that frame's own representation and never a raw
    frame. (A decoder on the frame's own representation is V4, the comparison.)
The weight beta is not one of these conditions (project lead, 2026-12-06 and
2026-12-07). It is a hyperparameter, searched on a logarithmic grid that spans
values below and above 1 and chosen on development data by the benchmark's
measure, with the readers' scores beside it. The theory says what holds above
a threshold for the exact information term (Section 5.3); with the estimates
actually used that threshold need not be 1, and no experiment is required to
locate it. The chosen value is reported as it is.

Two rules of procedure, which are not theory but keep the evidence usable:

P1. Measurements are those of the bench (Section 8), unchanged. Hyperparameters
    are chosen on development data; the reporting data of a gate is used once.
    Predictions are written before a run is launched.
P2. The claims and their wording belong to the project lead. An arm reports
    evidence for and against them and does not edit them.

The project's standing rules for the models the arms train themselves (Section
2): trained end to end from pixels; no EMA or target network; no stop-gradient
that turns one side of a prediction into a fixed target; no pretrained weights;
no augmentation; no reward, task label or action-prediction loss. They are the
project lead's rules, not consequences of the theorems. They hold on the
simulation track. The conversion of a released model follows Section 5.8: it
may start from the released weights, it keeps the base's own techniques unless
the theory names them as the flaw, and its encoder is trained by the objective.
(A statistic kept without gradient to steady an estimate,
such as a memory of recent encoder means or a running covariance, is not a
target.)

The first version of these plans numbered its rules I1 to I7. They map as
follows: I1 is T1; I2 is the standing rules; I3 (a weight above 1 in reported
models) is withdrawn, since the weight is a hyperparameter; I4 (nothing pins the
scale of a dimension) is now a default of Section 6 and no longer a rule; I5 is
T2; I6 and I7 are P1 and P2.

### 5.7 What an arm may use

Three classes, by the rule of 2026-12-07.

*Free.* Minor empirical choices and tactics are the arm's own, chosen by what
helps on development data and recorded in the run's configuration. No proposal
is needed.

F3. *Another context C_t*: more past frames, their encoder means without noise
    or their sampled representations, a forecast several steps ahead. Never the
    frame itself (T2).
F4. *An optimisation device*: learning rates and optimiser, architecture of
    encoder, predictor and decoder, batch composition, initialisation, a
    schedule of beta or of any weight that ends at the reported value, more
    samples in an expectation, further fitting of the predictor on fixed
    representations.

*Admitted with a justification.* Any technique, from existing work or new, that
can be justified under the theory, even loosely.

F1. *Another estimate of the same quantity*: of I(x_t; s_t) (equivalently of the
    entropy h(s_t)), of I(s_t; C_t), or of the rate. The entry says whether the
    estimate is a lower bound, an upper bound or neither, and what its bias is.
F2. *Another family for one of the three distributions*: the posterior q(s | x)
    within T1 (a categorical code, a learned variance); the transition prior
    (any density with a tractable likelihood); for V3, the decoder (any family,
    within T2).
F5. *A technique of an existing method*: a variance floor, a Gaussian
    regulariser on the representations, a normalised representation, clipping
    the KL from below ("free nats"), a memory of past representations, and
    whatever else a base brings with it (Section 5.8).

For F1, F2 and F5 the arm writes an entry in its `PROPOSALS.md` before the run:

1. what the technique is and where it comes from;
2. the justification: which term of the objective it estimates, bounds or
   replaces, or why it leaves T1 and T2 intact; and what the theory says it can
   cost (one of the two properties, no frame-specific noise and the true state
   kept, or the claim on size);
3. the check: a run with it and a run without it on the same data, read by the
   benchmark's measure and by LEAK and COVER.

It is kept if it helps and the check shows no loss of the two properties, or if
the loss is small and is reported with it. No approval is needed. When a
justification is new, the theory session is told through the frontier log, so
that it can be checked or tightened.

*Not in a reported model.* A change that breaks T1 or T2, and the weights
by action probabilities of Proposition 3.12 (decision of 2026-12-07). Such a
model may still be run as a diagnostic or as a labelled comparison (V4 is one,
the `collector` test another) and is reported as such.

What the theory says about four techniques that the first version of these
plans excluded. These are design-side calculations of 2026-12-07 for the
Gaussian encoder of Section 6, not yet checked by the theory session.

- *A term on the spread of the representations* (a variance floor, a Gaussian
  regulariser such as the public baseline's, a covariance penalty). The removal
  statement allows any added term that depends on the encoder only through the
  law of the representations (Theorem 4.1): an encoder with free randomness of
  its own can always put that randomness where the noise was, so such a term
  never makes noise worth holding. The Gaussian encoder has no free randomness
  beyond its fixed noise, so for it the weight matters. Take a floor that pays w
  per unit of variance up to variance 1, in a dimension that could hold only
  noise. Holding noise at variance a^2 changes the loss by

      - w a^2  +  ((beta - 1) / 2) ln(1 + a^2 / SIGMA^2)  +  GAMMA a^2 / 2,

  which is positive all the way to the floor when

      w  <  ((beta - 1) / 2) ln(1 + 1 / SIGMA^2)  +  GAMMA / 2       (0.73 at beta = 1.1 and 2.8 at beta = 2, for SIGMA = 0.1).

  In words: the floor is safe while it pays less for a unit of spread than a
  unit of spread made of noise costs. Below that weight it protects predictable
  content against collapse and cannot pull noise in. Above it a spare dimension
  is filled, with a copy of predictable content if the encoder finds one, which
  costs little, and otherwise with noise. (If the floor stands in place of the
  information term, beta - 1 becomes beta in the bound. A floor on the standard
  deviation, as in the content-and-geometry paper, pays more per nat at small
  scales and always pulls a little noise in; the arm states how much.) With a
  floor an unused dimension no longer goes to zero, so usage stops measuring the
  size of the true state; LEAK and COVER still apply.
- *A normalised representation.* Normalising each dimension over the batch is a
  floor of unlimited weight: every dimension must carry unit variance, with the
  consequence just described. Normalising each representation to a fixed length
  does not force a dimension to carry anything, leaves T1 and T2 intact, and
  makes the scale term unnecessary.
- *Clipping the KL from below at k nats per frame.* Write J_k for the objective
  with the rate replaced by max(rate, k). Then

      J_k(q°) - J_k(q)  >=  (beta - kappa_R) * I_q(s_t; x_t | tau_t)      whenever the rate of q° is still k or more.

  In words: the first k nats of rate are free, so a maximiser may hold up to
  max(0, k - r) nats of noise, with r the rate that the true state itself
  needs. The clip is harmless when k is below r, or when it is lowered to 0 by
  the end of training. A clip per dimension multiplies the free amount by d and
  works against the claim on size.
- *An EMA target, or a stop-gradient on the target side.* These change what is
  optimised: the update is then not the gradient of one objective, and the
  theorems, which are about maximisers of J, say nothing about the result. They
  are also excluded by the project's standing rules (Section 5.6).

### 5.8 Converting existing methods (project lead, 2026-12-07)

The arms need not start from an empty page. The ideal, in the project lead's
words: "we can turn related working method into our principled method and
convert each into our own and show their clear performance gains". For each
variant an arm may try several published working methods as the base. A base is
not mandatory: an arm uses its own model from scratch where that is better.

What a conversion is. The base's architecture, data, training recipe and
evaluation protocol stay, and its loss becomes the objective: fixed noise on
the encoder's output, the base's forecast loss replaced by the KL to a
predicted mean and variance, and the base's term against collapse replaced by
the variant's information term, with beta tuned as a hyperparameter. A base
whose encoder reads several frames, or whose posterior reads the past, gets one
more change: the representation of a frame is computed from that frame alone
(T1).

How a conversion is run, so that it stays cheap (project lead, 2026-12-07: a
step-by-step experiment may be too costly).

1. *Two rows carry the result:* the base as published, and the converted
   model. Only these two are run at the base's full budget with three seeds,
   and only under the headline conditions.
2. *Settings are chosen by a screen first,* on the cheapest task of the base's
   benchmark, in rounds that drop candidates: every candidate with one seed at
   a quarter of the budget; the best third with two seeds at half the budget;
   then the one chosen setting goes to step 1. Beta is the first setting
   screened.
3. *What each change contributes is measured once, cheaply,* in place of a
   ladder of full-budget steps: a two-by-two table on the screening task at
   the screening budget, with the base's forecast loss or the KL in one
   direction and the base's term against collapse or the information term in
   the other. Two of its four cells are the rows of step 1; the other two (one
   of them is "the base plus our components") cost two short runs each.
4. *The base's row on clean frames is not retrained when it need not be:* its
   released checkpoint, or its published number, is used once one run here
   reproduces it within 5 points.
5. *Comparisons are paired.* The base and the converted model are scored on the
   same start and goal pairs with the same planner seeds, on enough episodes
   that a difference of 5 points is outside the noise (at least 300 per model
   and training seed).
6. *A stop rule.* A converted model that is still more than 10 points below its
   base on every screened task after the second round is reported and its GPUs
   go to the other conversions.

What is not a conversion (decision of 2026-12-07, Section 2): a small head
trained on top of a frozen pretrained encoder. The objective has to be what
trains the representation. What is allowed: adding our components to an
existing model, and training from its released weights as the starting point.
In every reported model the encoder is trained by the objective.

What a conversion has to show, on the base's own benchmark and protocol and
against S0: at least parity on clean frames; a clear gain where the theory
predicts one, that is with frame-specific noise drawn onto the frames and with
larger representations; and the readers' scores (LEAK, COVER) beside the
benchmark's measure, so that the gain can be traced to what the representation
holds.

Two tracks:

- *Simulation.* The arms' own small models on the synthetic worlds, as Sections
  6 to 10 describe. This track justifies the theory and is nice to have
  (Section 2).
- *Benchmarks.* Conversions of working methods, or the arm's own model from
  scratch, whichever is better. This track carries the evidence.

Bases chosen for the first conversions, after the project lead's third message
of 2026-12-07 ("the most representative base closest to the design") and the
surveys of that day (`refs/2026-12-07-L-...md` for code, licences and costs;
`refs/2026-12-07-N-...md` for what readers reward and which benchmarks can be
trusted). An arm may try others. The argument is the same for every base (the
project lead, 2026-12-07): the base is made principled, its loss becoming the
objective, and the evidence is the failure case of the base that the theory
predicts, overcome by the converted model; parity where the base works is
checked beside it (coordination document, Section 7).

| Variant | Base, and where its result is recognised | What the conversion changes |
|---|---|---|
| V2, planning family | the content-and-geometry model (Ren et al., arXiv 2611.35007) in its own setup, as reproduced by the project: a variance floor, with a slowness term and a gated residual predictor in its full method. Its PushT, Cube and maze rows differ by 10 to 40 points | the floor replaced by the log-determinant and the forecast error by the KL with a predicted variance; the two extra parts removed |
| V1, planning family | no published contrastive world model is both representative and close. The contrastive variant is run in the same code as V2, and in the public JEPA baseline's pipeline on the two tasks of its suite that still separate methods (OGBench Scene and Cube) | the base's term against collapse replaced by the contrastive estimate |
| V3, and V4 beside it | DreamerV3, the reconstruction-based world model every reader knows, on control from pixels with a background redrawn in every frame, where it has published numbers (StarWM, arXiv 2609.30667). It carries both generative arms: converted once with the decoder shown a sample of the forecast (V3) and once with the decoder kept on the frame's own representation (V4, the comparison), so that the two differ only in what the decoder sees | for both: the posterior computed from the frame alone and one KL with one tuned weight; for V3 also the decoder shown a sample of the forecast |
| V2, Dreamer family | R2-Dreamer, a Dreamer with its decoder replaced by a second-moment term, on the same benchmark, where its published return falls from 936 to 158 when the frames are redrawn | the posterior computed from the frame alone; its term replaced by the log-determinant; one KL with one tuned weight |
| a source of a loss form only | the image method of arXiv 2610.10013 (no code release found): a KL that aligns the categorical representations of two views, plus an information term in closed form for categorical codes, weighted 0.1 against the KL at the end of a schedule | a third way to compute I(x_t; s_t): exact for a categorical code, bounded by the size of the code and not by ln N, with no Gaussian assumption (arm 1's document, Section 4.5) |

What is known here of arXiv 2610.10013 comes from one automated reading of its
text on 2026-12-07
(`frontier/records/literature/2026-12-07-K-arxiv-2610-10013-patch-level-ssl-and-the-objective.md`).
It is an image method with no world-model experiment. It uses an EMA teacher
and augmented views; a world model needs neither, since the next frame is the
second view, and the paper's own run without the teacher changes accuracy from
82.8 to 83.0 and segmentation from 48.1 to 47.0.

Procedure. An arm may start a conversion without asking. Before the first run
on a base it writes an entry in its `PROPOSALS.md`: the base, its code, weights
and licence, its protocol and published numbers, how its loss reads in the
notation of J (which term plays the information term, which the KL, what its
weight amounts to), and the steps. Needs the project lead's word first: a base
whose licence forbids research use, and a download of more than 200 GB.

## 6. The skeleton shared by the arms

Named constants. These are the defaults of the arms' own skeleton. Under
Section 5.7 an arm may change any of them; the values marked "searched" are
those it is expected to search.

| Name | Value | Role and reason |
|---|---|---|
| `SIGMA` | 0.1 | posterior standard deviation; with the scale term it puts kept content at about ten times the noise |
| `BETA` | searched | weight of the KL: a hyperparameter for every variant, searched on a logarithmic grid that spans values below and above 1 (first values 0.1, 0.3, 1, 3, 10) |
| `GAMMA` | 1 | weight of the scale term; `GAMMA` and `SIGMA` are one knob, so `GAMMA` is fixed |
| `H_CTX` | 3 on the synthetic worlds; the base code's value on benchmarks | number of past frames the predictor is given |
| `D_LIST` | 8, 16, 32, 64 | sizes of the representation |
| `SEEDS` | 0, 1, 2 | every configuration is run with three seeds |
| `INIT_STD` | 1 | standard deviation of each encoder mean at the first update (rule 2 below) |

Per window of frames, with one noise draw per frame:

    s_t      = m_t + SIGMA * eps_t                                eps_t independent across frames
    c_t      = m_t  (default)   or   s_t                          what the predictor reads of a past frame
    mu, v    = predictor(c_{t-H_CTX : t-1}, a_{t-H_CTX : t-1}),   v = SIGMA^2 + softplus(raw)
    rate_t   = 0.5 * sum_k [ ((m_tk - mu_tk)^2 + SIGMA^2) / v_tk - 1 + ln(v_tk / SIGMA^2) ]
    scale_t  = 0.5 * ||m_t||^2
    loss     = BETA * mean(rate) - R + GAMMA * mean(scale)

In words:

- *The context* (each arm's `CONTEXT` setting). The predictor reads either the
  past encoder means without noise (the default) or the past sampled
  representations. The removal statement holds for any finite context made of
  other frames, representations and actions (the theory document, Theorems 3.2 and 4.1), so
  it covers both; the information term, the rate and every measurement are the
  same in both. The sampled form is the one described to the project lead on
  2026-12-06, and every arm runs both on the synthetic worlds. The noise-free
  form is the default for two reasons. First, a record of this project on this
  pipeline: the same model reached 8 percent of PushT goals when the predictor
  read representations with independent noise in every frame, and 87 percent
  when that noise was correlated across frames at 0.8 (rows F7 and F8 of
  `experiments/lingjing_fullspec_20261102/CLOSEOUT_20261103.md`, branch
  `consolidate/20261121`). Independent noise of size `SIGMA` in two successive
  representations hides a movement smaller than `SIGMA`. Noise correlated
  across frames is not an option here, because it breaks property (E). Second,
  a calculation: with a sampled context a representation whose mean is zero
  everywhere is a local minimum of the loss of V1 and V2, and with a noise-free
  context it is not (arm 1's document, Section 4.3). Note that the keep rule of
  V2 in Section 5.3 is written for the sampled context; arm 2's document gives
  the design side's version for the noise-free one.
- `rate_t` is the KL from N(m_t, SIGMA^2 I) to N(mu, diag v) in closed form, in
  nats. It is zero for a dimension that the predictor forecasts exactly with
  variance SIGMA^2, and for a dimension that is not used (m = mu = 0). The
  variance is bounded below by SIGMA^2 because the KL is minimised at
  v = SIGMA^2 + (m - mu)^2; nothing is lost and the likelihood cannot diverge.
- `scale_t` is the cross-entropy of the representation to N(0, I) up to a
  constant. It stops exactly predictable content from growing without bound. It
  depends on the encoder only through the law of the representations, so the
  removal statement is unaffected by it (the theory document, Section 4.1).
- `R` is the arm's information term in nats per frame: the estimate of
  I(x_t; s_t) (arms 1 and 2), or the decoder's log-likelihood of the frame given
  the forecast (arm 3).
- Information term, rate and scale are computed on the same frames, those that
  have a forecast. Otherwise noise is rewarded on frames where it is not
  charged.
- For planning, a frame is represented by its encoder mean m_t. The probes read
  the representation itself, mean plus noise (Section 8.2).

Default implementation rules (an arm departs from one under Section 5.7):

1. No normalisation layer after the encoder's last linear layer, so that an
   unused dimension can go to zero and usage can be read. The public baseline's
   projector ends in a linear layer with nothing after it, so it qualifies as
   it is; its hidden batch norm does not pin the output's scale. A normalised
   output or a floor is admitted under Section 5.7, with what it does to the
   reading of usage stated. The rebuilt variance-floor model has a layer norm
   on its output; an arm that takes it as a base keeps or removes that layer by
   the same rule.
2. Initialisation: after building the encoder, pass one batch and multiply the
   weights of its last linear layer so that each output has standard deviation
   `INIT_STD`. This is done once. It starts every dimension in use, at ten times
   the noise, so that unused dimensions are driven down and used ones need not
   climb out of the noise.
3. The predictor's mean head is the base code's own output head (`pred_proj`
   in the public baseline); the variance head is one added linear layer on the
   same features.
4. Information term, rate and scale are computed in 32-bit floats whatever the
   autocast setting; log-determinants and pairwise distances are not stable in
   16 bits.
5. Every run logs, per update interval: the information term, mean rate, mean
   scale, and for each dimension of the representation the standard deviation
   of m over `SIGMA` ("usage").

## 7. Baselines and reference rows (run by the bench, once, for all arms)

| Row | What it is | Why it is there |
|---|---|---|
| `sigreg` | the public JEPA baseline (LeWorldModel) as published: squared forecast error plus its Gaussian regulariser at weight 0.09, with its own encoder, projector and predictor | the comparison for part A |
| `vfloor` | the variance-floor objective of the content-and-geometry paper (squared forecast error, a penalty when a direction's standard deviation is below 1, its slowness term), ported to the same encoder and predictor | the second comparison; a port, checked in Part 0, step 16. Its model is also a candidate base for arm 2 (Section 5.8) |
| `odec` | variant V4: a squared-error decoder with a fixed pixel variance `TAU` on the frame's own representation, with the same rate and scale terms | the decoder comparison of part B, and at a small beta the positive control of the noise probe |
| `rand` | the encoder at initialisation, untrained | the floor of every probe |
| `oracle` | the true state in place of the representation | the ceiling of forecast and planning measurements |

Each trained baseline gets the same budget of updates as an arm and a small
search of its own regulariser weight (three values around the published one,
chosen on development data), so that it is not handicapped. `odec` uses a fixed
pixel variance because with a fitted one a decoder on the frame's own
representation keeps the dot at every beta (the working record, Section 12.5, item 4), and the
boundary that part B predicts would not exist.

## 8. The measurements (fixed for all arms)

### 8.1 Two synthetic worlds with known answers

Both are generated by the bench with the same factor process and differ in how
a frame is produced. Each generated dataset comes with a *world card*: for every
component its entropy H_c, innovation entropy H_c^inn, predictable share
(H_c - H_c^inn) / H_c, the correlation r of its consecutive values, and (pixel
world) its pixel variance V_c, computed in closed form where possible and by
simulation otherwise, together with the kept sets that the rules of Section 5.3
predict for each variant at each value of beta.

For the pixel world the card also gives, for each noise component, the
threshold of V4 in units of 1 / (2 sigma_x^2), which is the quantity -D_n'(0)
of Proposition 4.3, and for each variant the range of beta on which it is right
(Proposition 4.6), saying when the range of V4 is empty. For a noise component
that shows one of K images n_1 to n_K with equal probability,

    -D_n'(0) = max over posteriors p on the K images of   || sum_k (p_k - 1/K) n_k ||^2  /  ( ln K - H(p) ),

computed numerically from the images as they are drawn (projected gradient
ascent from 20 starting points, the point masses among them). In words: the
squared pixel error that a code of the noise saves, per nat of the code, at its
best. For dots at places that do not overlap this is n Delta^2 rho_K; for the
flicker it is ||d||^2 / 2. The form for images that overlap is the design
side's reading of the definition of D_n and has not been checked by the theory
session.

Factor process (constants are named in `arms/config.py`; the values below are
the defaults):

| Factor | Dynamics | Role |
|---|---|---|
| pusher (2 numbers) | moves by the action plus small noise, inside the unit square | true state |
| block (2 numbers) | rests; moves when the pusher reaches it; on contact, with probability `SLIP_P` = 0.1 it takes an extra random displacement | true state, with an innovation that nothing predicts |
| colour (1 of `N_COLOURS` = 4) | drawn per recording, constant within it | true state that is fixed per recording |
| switches (bits) | independent; switch j flips with probability `FLIP_P[j]` in every frame | true-state components of controlled predictability; a switch with flip probability 0.5 is a fresh coin in every frame, that is, frame-specific noise |
| dot (1 of `K_DOT` = 64 places) | redrawn uniformly in every frame | frame-specific noise |
| flicker (1 bit) | a fair coin in every frame | frame-specific noise with little entropy and, in pixels, large variance |

Binary switches are used because a bit cannot be kept in a coarser version, so
"kept or dropped whole" holds for them (the working record, Section 12.5, item 3).

Actions come from the default data-collection policy, which reads the true
state and never the dot or the flicker: with probability one half a random walk
with momentum, otherwise a noisy step toward the block. It is of type (a) in the
theory document's Section 3.6.

World `vec` (vector world). A frame is 48 numbers: a fixed random two-layer
network applied to all factors, with no added noise. Discrete factors enter that
network as standardised scalar levels, the dot as the two coordinates of its
place. The true state can be read from a frame, and so can the dot: this world
tests whether an objective discards noise that is fully recoverable from the
frame. It trains in minutes on CPU.

World `pix` (pixel world). A frame is a 32 by 32 RGB image: the block a 6-pixel
square in its colour, the pusher a 3-pixel white square, the dot a square of
side `DOT_SIZE` = 2 at one of `K_DOT` places anywhere in the image, the flicker
a patch of side `FLICKER_SIZE` = 8 that shows one of two fixed random patterns,
each switch a patch of side `SWITCH_SIZE` = 2 in a strip. The dot may cover the
block or the pusher, so the noise does not enter additively.

Presets:

| Preset | Content | Used for |
|---|---|---|
| `core` | pusher, block, colour, dot, flicker | part A: Gates V and P, at every size of `D_LIST`; and the flicker scenario of part B |
| `ladder` | six switches with `FLIP_P` = (0.5, 0.40, 0.30, 0.20, 0.10, 0.02), colour, dot, flicker; no pusher and no block | the keep rules in the simplified world they were calculated for (independent discrete components): Gate L, and the scenario of the component that flips with probability 0.30. The true state holds at most 4.9 nats, below ln 1,024 |
| `rich` | sixteen switches at flip probability 0.02, colour, dot, flicker; no pusher and no block | the scenario of true-state content above ln N: 12.5 nats per frame. With N samples the cap leaves room for about (ln N - ln 4) / ln 2 switches: 6, 8 and 10 at N = 256, 1,024 and 4,096 |
| `small` (pixel world) | `core` plus one switch of a single pixel that flips with probability 0.20 | the scenario of a true-state variable small in pixels and partly random |
| `dotgrid` (pixel world) | `core` with `DOT_SIZE` in (1, 2, 3, 4, 6, 8) and `K_DOT` in (4, 16, 64, 256), dot and flicker in a reserved band | the threshold of V4 as a function of the size of the noise (Proposition 4.3), against V1 to V3 |
| `jitter` | `core` with the block drawn at its position plus fresh noise in every frame | the general case: a frame does not determine the true state (later stage) |
| `collector` (optional) | a world in which the data-collection policy follows frame-specific noise in most steps | Propositions 3.11 and 3.12; optional by the decision of 2026-12-07 (design below) |

Sizes: 4,000 training recordings, 500 development recordings and 500 reporting
recordings of 32 frames each.

In `ladder` and `rich` nothing is controlled, so actions are drawn at random and
carry no information.

The ladder, as the world card of `ladder` states it. The six switches have
predictable shares (0, 0.029, 0.119, 0.278, 0.531, 0.859). At beta = (1.02, 1.1,
1.25, 1.75, 4) the rules predict these numbers of switches kept:

| Rule | 1.02 | 1.1 | 1.25 | 1.75 | 4 | Source |
|---|---|---|---|---|---|---|
| exact rule (V1 below its cap): keep iff flip probability below 0.418, 0.324, 0.243, 0.135, 0.042 | 5 | 4 | 3 | 2 | 1 | theory document, Proposition 4.5 |
| V2, predictor reads sampled representations: below 0.351, 0.250, 0.160, 0.056, 0.002 | 4 | 3 | 2 | 1 | 0 | theory document, Section 4.5 |
| V2, predictor reads encoder means: below 0.414, 0.342, 0.272, 0.170, 0.066 | 5 | 4 | 3 | 2 | 1 | design side; not checked by the theory session |

In words: each step of beta drops exactly the least predictable remaining
switch; V2 with a sampled context is one step ahead of the exact rule at every
beta; V2 with the noise-free context follows the exact rule on this ladder. The
switch with flip probability 0.5 is frame-specific noise and is never kept. The
card also gives the thresholds corrected for the scale term, which moves them by
a few hundredths. For V3 the card evaluates its pixel rule with the residual
taken given a sample of the forecast, which is larger than given the context
(the theory document, Proposition 4.5 and its first note).

The `collector` world is optional (decision of 2026-12-07): it is built only if
the bench session has time after Part 0e, and no arm waits for it. It is not
`core` with a different policy. In `core` nothing is gained by storing the dot
even if the policy follows it. The effect needs the structure of the theory
document's example (Proposition 3.11): a true-state bit that matters for the
next state only under one action, and a policy that takes that action when a
noise bit is set, in most steps but not all (with probability `FOLLOW_P` = 0.9,
otherwise by a fair coin), so that the weights of Proposition 3.12 exist. The
bench builds it from that example
(`.tmp/identifiability-20261205/collector_reads_noise.py` on the main
checkout), stores with every step the probability of the recorded action under
the policy, and gives two sets of reporting recordings: one collected by the
same policy, one with actions chosen independently of the noise. Predicted
without weights: the noise the policy followed can be read from the
representation, and forecasts are worse on the second set. Predicted with the
weights w_t = p_0(a_{t-1}) / pi(a_{t-1} | history), multiplied over the steps
the predictor reads: neither. That weighted run is the only place where such
weights are used. The design is agreed with the theory session through the
frontier log before the world is generated.

### 8.2 Probes

The theory's statements are about the representation s_t = m_t + SIGMA * eps_t,
not about the encoder mean m_t. Content that sits in m_t far below the noise is
not in the representation: it carries almost no information through the noise,
and it does not move a distance between representations. A reader that rescales
its inputs would still find it. So the readers read the representation:

    reader input:  s_t = m_t + SIGMA * eps_t,   a fresh eps_t for every frame,
                   at fitting and at scoring

In words: a factor counts as held when it can be read through the posterior
noise. For a row trained without posterior noise (`sigreg`, `vfloor`, `rand`),
the encoder means are first multiplied by one number so that their mean variance
per dimension is 1, and the same noise is then added; the arms' means are not
rescaled, because their scale is part of what is measured. The score from the
noise-free m_t is recorded beside as a secondary number.

For a trained encoder and each factor, a reader is fitted on the representations
of 1,000 training recordings. It is scored on the development recordings during
a search, and on the reporting recordings when a gate is claimed. Two readers:

- a linear reader (ridge regression), and
- a small network (two hidden layers of 256 units), which decides whether a
  factor counts as readable, since content may be held in a form that is not
  linear.

Score, between 0 and 1: for a continuous factor the coefficient of determination
R^2, clipped at 0; for a discrete factor (accuracy - chance) / (1 - chance).

Controls, run by the bench before any arm: on `oracle` (the standardised true
state, read through the same noise) every true-state factor scores above 0.98;
on `rand` the scores are recorded as the floor; on `odec` with a small beta the
dot scores above 0.9. The last one is the positive control: it shows that the
reader can find the dot when the dot is in the representation. A "dot not
readable" result counts only for a reader that passed it on the same world.

### 8.3 Indices

    LEAK  = largest probe score among the frame-specific noise factors
            (dot position, flicker, a switch with flip probability 0.5)
    COVER = smallest probe score among the true-state factors
            (pusher, block, colour; in worlds with switches, those the card predicts as kept)

In words: LEAK is how well the worst-excluded noise can be read; COVER is how
well the worst-kept true-state variable can be read. Thresholds:
`LEAK_MAX` = 0.1, `COVER_MIN` = 0.9. A value between is "partial" and is
reported as such.

Also recorded for every run:

- *Usage*: for each dimension of the representation, the standard deviation of
  m over `SIGMA`; the number of dimensions above 1 ("in use").
- *Rate and information term* in nats per frame.
- *Signal over noise*: for each true-state factor, the score through the noise
  next to the score from m_t. A large difference means the factor is held near
  the noise level.
- *Forecast quality*: the probe score of each true-state factor read from
  encoder means rolled forward 1, 5 and 10 steps by the predictor's mean; and
  the *contraction* of a rollout, the distance of the rolled mean from the data
  mean over that of the encoded mean at the same step.
- *Redundancy*: the score of a small network that predicts each dimension in
  use from the other dimensions of the same frame.

### 8.4 Benchmarks

The first benchmark is PushT by default: its harness, its baseline numbers and
its planning protocol exist on this cluster. It is not mandatory (project lead,
2026-12-07): another benchmark may serve method development and presentation
better. The bench session writes a benchmark proposal while Part 0e is being
built (Part 0, step 16a), and the project lead decides whether the first
benchmark changes. Wherever these plans say PushT in a benchmark part, read
"the first benchmark". TwoRoom and Cube follow after Gate B2 by default. The
bench provides for each benchmark:

- the training data and the public baseline's own encoder, projector,
  predictor and trainer as they run on this cluster, with the loss replaced by
  an arm's loss through one interface;
- the *established planning protocol* of the project (Part 0e), unchanged, and
  the success rate under it: on the development planning seeds during a search,
  on the reporting planning seeds when a gate is claimed;
- probes of the simulator's true state (PushT: pusher position, block position,
  block angle as sine and cosine) from the representation;
- *noise overlays*, applied to training frames and, with fresh draws, to the
  frames and goal images seen at planning time: `dot` (a disc of random colour
  at a random place in every frame, of radius `DOT_RADIUS` = 4 percent of the
  image side by default, and 2 and 8 percent in the size series) and
  `flicker` (a patch of side 25 percent of the image in one corner that shows
  one of two fixed patterns at random in every frame). A representation that
  holds the noise gives a goal distance polluted by the goal image's own draw;
  that is how the overlays reach planning;
- the reference rows of Section 7 under every condition an arm is tested in.

An arm that changes the number of frames per update trains for the same number
of frames seen as the baseline at the same number of epochs.

Details of the PushT harness are in Part 0e, steps 13 to 16.

Candidates that the benchmark proposal weighs. None is chosen; the list is the
design side's, from the project's literature notes.

| Candidate | What it would add, and what to check |
|---|---|
| the other tasks of the public JEPA baseline's suite (TwoRoom, Reacher, Cube), which the pinned harness already runs | more tasks at about the cost of PushT, with released checkpoints of the baselines |
| the goal-image planning tasks of the JEPA world models on frozen encoders (PointMaze, Wall, Meta-World reaching, deformable objects) | a direct comparison with DINO-WM and JEPA-WMs, which release checkpoints |
| control tasks with distracting backgrounds, on which the nearest published methods without a decoder report (literature note H) | the community's usual test of what a representation discards. Two things to check: they are driven by reward, which these plans do not use; and a background video is predictable, so by this theory it is content to keep and not frame-specific noise. Only a background redrawn in every frame tests the claim (one published method, TPC, reports such an experiment) |
| manipulation suites with perturbed observations (LIBERO-Plus) and real robot data (DROID) | the benchmarks on which robot-learning papers are compared. They need a policy head or a base to convert (Section 5.8) |

## 9. Part 0: build the test bench (one session, before the arms)

The session that builds the bench claims the frontier direction
`arms-test-bench`. Steps are numbered through all parts.

**Part 0a. Workspace and launcher (smoke jobs only).**

1. From the main checkout: `git worktree add .tmp/wt-arms-bench -b lingjing/arms-bench runs/own-cluster-20261121`.
   That branch holds the public baseline's trainer as it runs on this cluster
   (`as_jepa_lewm/`, `as_jepa_tools/`), which Part 0e needs. All new code goes
   under a new top-level folder `arms/`. Existing files of `as_jepa_lewm/` and
   `as_jepa_tools/` are extended only by adding files or registry entries; no
   existing behaviour changes. Nothing under `runtime/` or `jobs/` is touched.
   Outputs go to `experimental_results/arms/<direction>/<stage>/<run_id>/`,
   generated data to `datasets/synthetic/arms/`; add both to `.gitignore`.
2. Environment: the uv environment of the main checkout,
   `.tmp/own-cluster/venv` (Python 3.12, torch 2.7.0), with the paths of
   `.tmp/own-cluster/env.sh` pointed at your worktree. Use it as it is. If a
   package is missing, do not install into it: build `arms/.venv` with `uv` from
   `.tmp/own-cluster/requirements-frozen.txt` plus the addition, and write down
   why.
3. `arms/launch/submit.py`, the only way a run is started. Model it on
   `.tmp/own-cluster/jobs/` (`submit_train.sh`, `train_worker.sbatch`,
   `eval_worker.sbatch`, `prep_data.sbatch`). It writes a job script for a
   guarded worker (the worker refuses to run outside a scheduler allocation),
   copies the commit hash and the resolved configuration into the run folder,
   and registers the run with the frontier helper's `run add`.
   - CPU runs: `--account=k2m --partition=cpuonly --qos=cpuonly`; if that
     partition is blocked by the group's node limit, `--partition=main
     --gres=gpu:0`.
   - GPU runs: `--partition=lowprio --qos=lowprio --gres=gpu:1 --requeue` by
     default, so every GPU run must resume from its last checkpoint;
     `--partition=main --qos=k2m` only when `squeue -u $USER` shows room under
     the cap of 48.
   - It refuses a GPU job while `arms/LIMITS.yaml` holds no approved limit for
     the direction, and when the direction's GPU-hours (from `sacct`) would pass
     the limit.

   Done when: a CPU smoke job runs 100 updates on a 16-recording dataset through
   the launcher and appears in `frontier/records/runs.jsonl`.

**Part 0b. The two synthetic worlds (CPU).**

4. `arms/arms/worlds/`: `factors.py` (the factor process of Section 8.1),
   `vec.py` and `pix.py` (the two ways of producing a frame), `policies.py`
   (the default data-collection policy), `cards.py` (the world card, with the
   three rules of the ladder table, the threshold of V4 and the ranges of beta
   of Section 8.1).
   The contact rule and the vector mixing may start from
   `~/code/sparse-update/scripts/toy_price_compare.py` (read it; copy what is
   needed; do not edit that repository).
5. `arms/tests/test_worlds.py`: the same seed gives the same data; the card's
   entropies agree with estimates from one million simulated steps within 1
   percent; for the default `FLIP_P` the predictable shares are (0, 0.029,
   0.119, 0.278, 0.531, 0.859) and the card reproduces the three rows of the
   ladder table of Section 8.1; in `core` the block moves in at least one frame
   in ten; in `rich` the entropy of the true state per frame is 16 ln 2 + ln 4,
   above ln 4,096; for dots at places that do not overlap, the card's threshold
   of V4 equals n Delta^2 rho_K within 1 percent, with rho_K = 0.607, 0.345,
   0.238 and 0.180 for K = 4, 16, 64 and 256, and for the flicker it equals
   ||d||^2 / 2.
6. Generate the presets `core`, `ladder` and `rich` for both worlds and
   `small` and `dotgrid` for the pixel world, to
   `datasets/synthetic/arms/<world>-<preset>-v1/`, each with its card and a
   sheet of 64 random frames. `jitter` is a later stage; `collector` is optional
   (Section 8.1).

   Done when: the tests pass in a scheduler job and the cards exist.

**Part 0c. Models, losses, training and measurements (CPU).**

7. `arms/arms/models/`: encoders (for `vec` a network 48-256-256-d; for `pix`
   four convolutions and a linear layer to d), neither with a normalisation on
   its output; `init.py` (the rule of Section 6); `predictor.py` (reads `H_CTX`
   representations and actions; a mean head and a variance head); `decoder.py` (the
   mirror of each encoder).
8. `arms/arms/losses/`: `rate.py` and `scale.py` (Section 6); the three modules
   for the information term, as in the arms' documents (`info_nce.py`, `info_logdet.py`,
   `info_fdec.py`), written once here so that the skeleton can be tested, then
   owned by the arms on their branches; `baselines.py` (`sigreg`, `vfloor`,
   `odec`). The Gaussian regulariser is the public one
   (`stable_worldmodel/wm/loss.py` in the pinned copy at
   `.tmp/own-cluster/stable-worldmodel`, weight 0.09). The variance floor and its
   slowness term follow `~/code/sparse-update/models/infojepa_modules.py`
   (lines 61 to 78) and `~/code/sparse-update/models/visual_world_model.py` (lines 406 to 415), with
   their weights (100 and 0.01). All loss terms are computed in 32-bit floats
   whatever the autocast setting.
9. `arms/arms/train.py` with `arms/arms/config.py` (every constant of Sections 6
   and 8 by name; each run writes its resolved configuration), the batch sampler
   of `R_REC` recordings by `F_FRAMES` frames, the logging of Section 6, and
   checkpoints. `arms/arms/eval.py`: the probes, indices and other records of
   Sections 8.2 and 8.3; it writes `metrics.json` and appends one line to the
   direction's `results.jsonl`.
10. `arms/tests/`: the closed-form rate against a sampled estimate (within 1
    percent); zero rate and zero gradient of the information term for a dimension held at 0; the
    initialisation rule gives standard deviations within 5 percent of
    `INIT_STD`; with the information term removed, a short run drives every dimension
    below the noise (the rate and the scale term alone must collapse the
    representation).

    Done when: the tests pass in a scheduler job.

**Part 0d. Controls and reference rows on the synthetic worlds (CPU).**

11. Run `rand`, `oracle`, `odec` (at a small beta, to keep everything),
    `sigreg` and `vfloor` on `vec`-`core` and `pix`-`core` at every size of
    `D_LIST`, three seeds, each trained baseline with its three-value search;
    and `sigreg`, `vfloor` and `odec` once on each scenario world (`ladder`,
    `rich`, `small`) at d = 32. Check the controls of Section 8.2. Write
    `arms/reference/synthetic-v1.md`: per factor the probe scores through the
    noise and from m_t, LEAK, COVER, usage.
12. Write `arms/README.md` (how to generate a world, run an arm, plug an information term,
    read the results; the schema of `results.jsonl`; the card template of
    Section 12). Tag the commit `bench-v1-synthetic`. Log a `handoff` entry for
    the three arm directions. Report (Section 12).

    Done when: the controls pass, the reference tables exist, and a second
    worktree checked out at the tag reproduces one reference number by
    following the README alone. The arms may start from this tag.

**Part 0e. The PushT harness (GPU; only after a GPU limit is approved).**

Part 0e needs Part 0a and the losses of step 8. It does not need Parts 0b and
0d: once the GPU limit is approved, step 13 and the first item of step 16 (the
loader's timing and the reproduction of the public baseline) may run while the
synthetic parts are being built. The benchmark is on the critical path; the
synthetic worlds are not (Section 10).

Named quantities, computed from the data and the public configuration and not
retyped by hand:

| Name | Value | Source |
|---|---|---|
| `D_BASE` | 192 | the public baseline's representation size |
| `EPOCH_UPDATES` | 15,265 | 1,953,994 windows of 4 frames at batch 128 |
| `EPOCHS_PUBLISHED` | 10 | the public baseline's paper; its configuration file says 100 |
| `EPOCHS_DEV` | 2 | development runs |
| `EPOCHS_B2` | 3 | the conditions of Gate B2, for arms and baselines alike |
| `PLAN_SEEDS_DEV` | 42, 43, 44 | the project's primary planning seeds, 50 episodes each |
| `PLAN_SEEDS_REPORT` | 1042, 1043, 1044 | the project's fresh planning seeds, 50 episodes each |

The established planning protocol, fixed for every row: the public evaluation
script with cross-entropy-method search of 300 samples, 30 iterations and 30
elites; a horizon of 5 action blocks, 5 blocks executed before replanning; the
goal is the same recording 25 environment steps later; a budget of 50
environment steps; cost the squared distance between the last predicted representation
and the goal's representation; starts drawn from the 934 held-out recordings; success by
PushT's own criterion at any step within the budget. Recorded for the public
baseline on this protocol, three training seeds: 90.89 percent on the primary
seeds and 87.33 on the fresh seeds at 10 epochs; 84.89 and 78.67 at 3 epochs
(`experiments/lingjing_fullspec_20261102/CLOSEOUT_20261103.md` on branch
`consolidate/20261121`). Published: 96.0.

13. Data and loader: training frames from
    `datasets/processed/pusht-lance-full-v1/` and planning data from
    `datasets/original/lewm-pusht-h5/pusht_expert_train.h5` (both on the main
    checkout). The unchanged loader limits training to 1 to 2.5 seconds per
    update; `.tmp/own-cluster/fast_bank.py` reads the same rows with `pread`
    and was verified bit-identical on CPU but never timed on a GPU. Time it
    (`--bank-reader pread --workers 16 --cpus 20`); the target is at most 1.5
    times the 0.099 seconds per update of GPU work. One planning episode took
    about 60 seconds, almost all of it loading the HDF5 file: measure a run of
    150 episodes and bring it under 30 minutes.
14. `arms/bench/pusht/`: registry entries in `as_jepa_lewm/factory.py` that
    build the public baseline's encoder, projector and predictor (entry `base`,
    mode `L0`, windows of 4) with a loss from `arms/arms/losses/` in place of
    its own, a variance head parallel to `pred_proj`, and the representation size as a
    parameter (a linear layer into and out of the predictor when it differs
    from `D_BASE`). The projector already ends in a linear layer with no
    normalisation after it, as Section 6 requires. One file,
    `arms/bench/pusht/protocol.yaml`, holds the protocol above; arms never edit
    it. The planning wrapper is `as_jepa_tools/planning.py` with
    `planner_entry.py`. A trap of the earlier specifications: the first one drew
    starts from the whole planning file; use the wrapper's restriction to the
    held-out recordings.
15. Overlays, `arms/bench/pusht/overlays.py`: `dot` is the existing
    `domain="dot"` of `as_jepa_lewm/model.py` (lines 141 to 159: a disc of
    radius 4 percent of the image side, random place and colour, keyed by the
    frame's row), with the radius made a parameter `DOT_RADIUS`; `flicker` is
    new and built the same way. Check, and add if
    absent, that the frames and the goal image seen at planning time receive
    fresh draws. The true-state probes (`arms/arms/metrics/probes.py`, on representations
    exported from the model) read the simulator's true state stored with the frames:
    pusher position, block position, sine and cosine of the block's angle; and
    the overlay's own variables.
16. Reproduce and fill the reference rows:
    - `sigreg` at `EPOCHS_PUBLISHED`, three seeds: within 5 points of the
      recorded 90.89 and 87.33. If not, stop and report; no arm is compared
      with a baseline that does not reproduce.
    - `vfloor` on the same encoder and predictor at `EPOCHS_PUBLISHED`, three
      seeds, with its three-value search at `EPOCHS_DEV`. This is a port, not
      the paper's model: in the sparse-update project the same terms grafted
      onto another model lost about 50 of 150 goals. If the port is more than 10
      points below `sigreg`, mark it "port not faithful" in the reference
      table, and give as the reference for the method its faithful rebuild in
      its own setup (84 percent of 300 goals under its own planner;
      `~/code/sparse-update/docs/research/diagnosis_20261128_results.md`),
      without a numerical comparison with the arms.
    - At `EPOCHS_B2`, three seeds each: `sigreg`, `vfloor` and `odec` on clean
      frames at `D_BASE` and at 2 and 4 times `D_BASE`, with the `dot` overlay
      and with the `flicker` overlay. `odec` on clean frames is the reference
      for the regime of little noise, the one regime in which the theory says
      V4 is right (Section 5.3). Before these runs `odec` gets its three-value
      search of beta on clean frames at `EPOCHS_DEV`, with the pixel standard
      deviation `TAU` fixed at 1 in the units of the normalised image.

    Write `arms/reference/pusht-v1.md`; tag `bench-v1`; log a `handoff` entry
    for the arms; report.

    Done when: the public baseline reproduces, the reference table is complete,
    and the measured seconds per update and minutes per evaluation are in the
    README.

16a. The benchmark proposal (no GPU; written while the runs of step 16 are in
    the queue). One page in the bench's direction record on the candidates of
    Section 8.4. For each: the condition it offers for the claims (noise redrawn
    in every frame, the size of the representation, content above ln N), the
    harness, data and released baselines available on this cluster, the cost of
    one training run and one evaluation, and where the community reports on it.
    It ends with a recommendation for the first benchmark. The design side puts
    it to the project lead.

**Part 0f. TwoRoom and Cube (downloads and GPU; after an arm passes Gate B1 and after approval).**

17. Neither dataset is on this cluster. Sources named in the collaborator's
    dataset cards (`experiments/hardtasks20261030/data-contracts/` on branch
    `origin/cleanup/remote-code-20261105`): the public TwoRoom data (3.4 GB
    compressed; 10,000 recordings) and the public Cube data (46 GB compressed;
    10,000 recordings). Downloading them needs the project lead's approval.
    The collaborator's strict success rules for both are recorded in the same
    branch; use them as the protocol.
18. TwoRoom with the door redrawn per recording does not exist as data. Design
    it with the public environment
    (`.tmp/own-cluster/stable-worldmodel/stable_worldmodel/envs/two_room`):
    how the door's place is drawn, how recordings are collected, how many.
    Write the design as a proposal in the bench's direction before generating
    anything.

## 10. The ladder of gates (the same for every arm)

A gate is passed when its condition holds in at least 2 of 3 seeds and the third
seed did not collapse (COVER above 0.5). The value of beta is the same for all
sizes of the representation at a gate: the claim on size does not allow retuning
per size.

| Gate | World | Condition |
|---|---|---|
| U | none | the arm's unit checks pass (its document, Part A) |
| V | `vec`, `core`, d in (8, 16, 32) | one value of beta gives LEAK <= 0.1 and COVER >= 0.9 at all three sizes |
| L | `vec` and `pix`, `ladder`, d = 32 | at each of the five values of beta the kept switches respect the order of predictability, and at least four of the five kept sets match the row of the ladder table that applies to the arm and its context, leaving out a switch whose flip probability is within 0.03 of the limit. For V3: the switch that is pure noise is dropped and the most predictable switch is kept at every beta tested |
| P | `pix`, `core`, d in (16, 32, 64) | as Gate V, on pixels |
| B1 | PushT, clean frames, size `D_BASE`, `EPOCHS_PUBLISHED`, three training seeds, the reporting planning seeds | planning success not more than `PARITY_MARGIN` = 5 points below `sigreg` on the bench (and below `vfloor`, if its port is faithful); COVER on the simulator's true state not more than 0.05 below theirs |
| B2 | PushT at `EPOCHS_B2`, three seeds: clean frames at `D_BASE` and at 2 and 4 times `D_BASE`; with `dot`; with `flicker` | under each overlay, success not more than 5 points below the arm's own clean result at the same budget and LEAK <= 0.1; at each size, success within 5 points of the size `D_BASE`. The baselines' numbers under the same conditions are reported beside, whatever they are |
| B3 | TwoRoom with the door redrawn per recording; Cube | the door's position readable (score >= 0.9), planning through the moved door not more than 5 points below the best baseline; Cube at parity |

Synthetic gates do not hold an arm up. This applies the decision of 2026-12-07
("nice to have, and if they fail, we can skip them"), in the design side's
reading (Section 3, item 4):

- Gate U is required of every arm before anything else. It tests the code
  against the formulas, not the method against a world.
- Gates V, L and P each have an effort limit: the cards planned for the gate in
  the arm's document, then at most `SYN_EXTRA_CARDS` = 4 further cards from the
  arm's search programme (its Section 7), in the order given there.
- A gate that is not passed when the limit is reached is *closed*. The arm
  completes the gate's report with what failed, the diagnosis so far and the
  measurements, logs a `finding`, logs a `handoff` entry for the theory
  session, and goes on to the next part. Closing a gate does not hide it: the
  result is reported in full. A closed gate can still be passed later, and the
  arm may return to it while its GPU jobs wait in the queue.
- The benchmark parts start when Gate U holds, a GPU limit is approved, the
  bench's tag `bench-v1` exists, and each of Gates V and P is passed or closed.
  Gate L and the scenarios never hold the benchmark parts up.
- An arm that reaches the benchmark with Gate V or Gate P closed starts there
  with single development runs (`EPOCHS_DEV`, one training seed) and reads
  usage and the true-state probes before any run at `EPOCHS_PUBLISHED`. If no
  development run uses the representation (no dimension with usage above 1),
  the arm works through its search programme on the benchmark inside the
  tranche of Gate B1 and reports.

The scenarios of part B (Section 5.4) are not gates: nobody passes or fails
them. Each arm runs `rich`, `ladder`, `small` (pixel world) and `dotgrid` (pixel
world) when its CPU work allows, before or beside the benchmark parts, and
reports, for each, what its variant kept and dropped beside what the theory
predicted for it. A variant that is predicted to fail a scenario and does is
evidence for part B. A scenario whose runs do not train is tried once more with
the settings of the arm's nearest passed gate and is then left with a note.

What a gate does not require: that an arm beats the baselines on clean
benchmarks. The expectation on record is parity there, and a difference with
overlays and with larger representations. Whether that difference appears is a
finding either way; if the baselines also pass B2, the report says so.

After B3 an arm continues with its standing list (its document, last part).

## 11. Limits

This section applies to work on the project's own cluster. For the
collaborator's machines the coordination document holds (Section 3, item 2).
Proposed by the design side; not approved. Until the project lead approves a
GPU limit, only the parts marked CPU run.

| Who | CPU parts | GPU, first tranche |
|---|---|---|
| bench | Parts 0a to 0d: at most 96 cores at a time | Part 0e: 200 GPU-hours |
| arm 1, contrastive | Parts A to D: at most 96 cores at a time | Gates B1 and B2: 150 GPU-hours |
| arm 2, variance-based | Parts A to D: at most 96 cores at a time | Gates B1 and B2: 150 GPU-hours |
| arm 3, forecast decoder | Parts A to C: at most 96 cores at a time | Gates B1 and B2: 200 GPU-hours |

Where the figures come from: the public baseline takes 0.099 seconds of GPU work
per update, so 10 epochs are about 4 to 6 GPU-hours once the loader of step 13
is in place and about 20 with the unchanged loader; a decoder adds to that; an
evaluation is to take under half a GPU-hour. If step 13 does not reach its
target, the bench reports before spending the tranche.

The runs added on 2026-12-07 are inside these figures, not on top of them: the
baselines on clean frames at `EPOCHS_B2` (about 20 GPU-hours of the bench's
200), the size series of the dot for V3 and V4 (about 45 of arm 3's 200), and
the largest dot for arms 1 and 2 (about 7 of each arm's 150). With the faster
loader the planned runs come to roughly 140, 65, 65 and 125 GPU-hours for the
bench and the three arms; the rest of each tranche is for the search.

- GPU-hours are counted from the scheduler's accounting and kept as a table in
  the direction's record. A session stops and reports when its tranche is
  spent, or when a gate is passed and the next needs a new tranche.
- Gate B3 and Part 0f have no tranche yet.
- Needs the project lead's approval in every case: any GPU job before a limit
  is approved; any use of machines other than this cluster; downloading a
  dataset or a released model's weights; pushing a branch; starting another
  session; presenting as a result a model that breaks T1 or T2 or that keeps a
  frozen pretrained encoder; a change of the first benchmark.
- A synthetic run takes minutes to an hour on 8 to 16 cores. If the CPU
  partition is blocked for more than half a day, say so in the record and
  wait; do not move synthetic runs to GPUs without approval.

## 12. Records and reporting

Frontier directions (claim yours at the start):

| Direction | Work |
|---|---|
| `arms-test-bench` | Part 0 of this document |
| `arm-contrastive` | arm 1 |
| `arm-gaussian` | arm 2 |
| `arm-forecast-decoder` | arm 3 |

- **Per experiment**: one card, `arms/experiments/<arm>/cards/NNNN-<slug>.md`,
  committed before launch with the question, the statement or failure it tests,
  the single change, and the predicted numbers; completed after the run with the
  result table, the reading and the decision. One line per run in
  `arms/experiments/<arm>/results.jsonl` (schema in `arms/README.md`). Every
  launch is recorded with the frontier helper's `run add`.
- **Per gate**: a report in the report form of the communication guide (bottom
  line; where the arm stands against the goal, claim by claim; what is needed
  from the project lead, or nothing; what happens next and when the next report
  comes), written with the `cold-read` skill, and the direction's record, the
  experiment items of `frontier/MANUSCRIPT.md` and the claim's reading brought
  up to date first. A gate that fails after its budget, and a synthetic gate
  that is closed (Section 10), are reported in the same form, with the
  diagnosis.
- **Between gates**: no message to the project lead unless a limit would be
  crossed or an item of Section 3 is needed. A status line in the direction's
  record at least once a day while jobs run.
- **To the theory session**: a question or a result that bears on a statement is
  written as a `handoff` entry in the frontier log for the direction
  `identification-theory`. The theory session answers there.
- **Between arms**: an arm does not tune against another arm and does not read
  another arm's results to choose its settings. Comparisons across arms are made
  by the design side from the common measurements.

## 13. Risks and responses (bench)

- *A probe misses content that is there.* The positive control of Section 8.2
  must pass on every world before that world is used. If it fails, enlarge the
  reader, not the threshold.
- *A baseline is handicapped by the port.* Each baseline must reproduce its
  recorded number on clean PushT within 5 points before any arm is compared with
  it (Part 0, step 16). If it does not, stop and report; do not compare.
- *The planner's settings drift.* The established protocol is written into one
  configuration file by the bench and never edited by an arm. A known trap of
  the base code is recorded in Part 0, step 14.
- *An arm needs a change to a measurement.* It writes the request to the bench's
  direction; until it is granted the arm uses the bench as it is. Results always
  record the bench's version.
- *Two sessions edit the same file.* Each session has its own worktree and
  branch; shared files are changed only by the bench session.
- *An admitted technique raises the benchmark number and hides a loss of the two
  properties.* The check of Section 5.7 reads LEAK and COVER with and without
  the technique, not only the benchmark's measure, and the report gives both.
- *A base model brings a technique that breaks T1 or T2* (an encoder that reads
  several frames, a decoder on the frame's own representation). That technique
  is the flaw the modification removes; the unmodified base is the comparison.

## 14. Starter prompt (bench session)

This prompt is for a session on the project's own cluster. For the
collaborator's sessions, the prompts are in their three plans.

> Carry out Part 0 (Section 9) of
> `docs/lingjing/handoff/2026-12-06-arms-00-common-foundation-and-test-bench.md`
> in `~/code/SPT-JEPA` (read it on the main checkout): build the shared test
> bench for three arms of one world-model objective. The decisions in its
> Section 2 are settled. Claim the frontier direction `arms-test-bench`, work in
> the worktree and on the branch that step 1 names, and take the parts in
> order: 0a to 0d need no GPU; 0e starts only after a GPU limit is approved; 0f
> later. Ask the project lead only about the open items of Section 3 or before
> crossing a limit. Commit each verified step locally, push nothing, tag
> `bench-v1-synthetic` when Part 0d is done, and report as Section 12 says.
