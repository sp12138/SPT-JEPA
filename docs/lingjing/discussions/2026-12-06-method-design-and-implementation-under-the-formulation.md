# The method under the formulation: one loss, where each branch goes, and what is still open (2026-12-06)

Status: a proposal for discussion. Nothing run, nothing approved. It builds on
the consolidation of the same date
(`2026-12-06-training-objective-standard-notation-theory-and-implementations.md`,
called "the notation note" below) and uses its notation. One-number checks were
recomputed for this note (Section 8).

## 1. Summary

With a fixed posterior standard deviation, the objective of the notation note is
exactly one loss with three terms, per frame that has a forecast:

    L_t = beta * NLL_theta(s_t | s_<t, a_<t)  -  h(s_t)  +  0.5 * ||m_t||^2

- `NLL_theta`: negative log-likelihood of the sampled latent under the transition
  prior (the predictor outputs a density).
- `h(s_t)`: differential entropy of the noisy latent's marginal, the only term
  that has to be estimated.
- `0.5 ||m_t||^2`: the cross-entropy of the latent to N(0, I), up to a constant.

Every branch on record is a choice inside one of these terms, or sits outside the
loss:

| Branch on record | Place under the formulation |
|---|---|
| contrastive | estimator of h(s_t), lower bound, no shape assumed |
| spread (variance floor, log-determinant) | estimator of h(s_t), Gaussian upper bound |
| Gaussian regulariser (SIGReg) | h(s_t) and the N(0, I) term together, as a constraint |
| pixel decoder reading the forecast | optional estimator of the predictive information; otherwise a generator on a frozen state |
| sparse update, copy gate | family of the transition prior |
| generative (flow) predictor | family of the transition prior |
| multi-step rollouts | training of the predictor only |
| planner cost | NLL of the goal latent under the rolled prior |

Fixed by the theory or by a units argument: the posterior, the form of the three
terms, the coefficient pairing, beta, the weight of the N(0, I) term. Not fixed
by the theory: the estimator of h(s_t). Two candidates are equally justified and
have different known weaknesses, so both run in the first test.

## 2. Derivation of the single loss

Posterior q(s_t | x_t) = N(m_t, sigma^2 I), m_t = e(x_t), sigma fixed. Then
h(s_t | x_t) = (d/2) ln(2 pi e sigma^2) is a constant, and

    I(x_t; s_t) = h(s_t) - const,
    KL(q(s_t | x_t) || p_theta(. | c_t)) = -const - E_q log p_theta(s_t | c_t),   c_t = (s_<t, a_<t).

So I(x_t; s_t) - beta KL = h(s_t) + beta E log p_theta(s_t | c_t) + const. Adding
the term against N(0, I) with weight gamma per frame gives, as a loss,

    L_t = beta * NLL_theta(s_t | c_t) - h(s_t) + gamma * 0.5 ||m_t||^2.

Two consequences.

(a) The coefficient pairing of the notation note (Section 2, "which coefficient
multiplies the KL") disappears as a design choice. The contrastive term with the
transition prior as critic, paired with lambda, is

    E log p_theta(s_t^i | c_i) - E log (1/N) sum_j p_theta(s_t^i | c_j) + lambda E log p_theta(s_t^i | c_i),

and the contrastive term with the posterior as critic, paired with beta, is

    - E log (1/N) sum_j q(s_t^i | x_j) + beta E log p_theta(s_t^i | c_i).

Both are beta * E log p_theta minus the log of a mixture density evaluated at the
sampled latent. They differ only in the mixture that stands for the marginal of
s_t: the batch's posteriors (centres m_j, width sigma) or the batch's transition
priors (centres mu_j, widths sigma_theta,j). So there is one loss, and "which
estimator" means "which estimate of h(s_t)".

(b) With gamma = 1, entropy and the N(0, I) term combine exactly:

    h(s_t) - E[-log N(s_t; 0, I)] = -KL(p(s_t) || N(0, I)).

The objective is then: minus the KL from the noisy latent's marginal to N(0, I),
plus beta times the predictive log-likelihood. The first part is the target of
the Gaussian regulariser, written as a KL and measured through the posterior
noise. The difference from a JEPA with that regulariser is therefore not the
Gaussian reference. It is that (i) both parts are in the same unit, so they trade
at a stated rate instead of one being a constraint, (ii) the forecast is scored by
a log-likelihood with a learned variance in place of a squared error, and (iii)
beta is above 1. Under this trade a latent dimension with nothing predictable is
better off at zero than Gaussian: for one dimension at sigma = 0.1 and beta = 1.1,
holding unpredictable content at unit scale costs 0.73 nats per frame more than
holding nothing (Section 8). A constraint that all d dimensions be Gaussian has no
such exit.

This identity sharpens the comparison with arXiv 2607.13612 (the Gaussian
regulariser read as a variational free energy with a constant-noise encoder),
which was read only as an abstract. That paper must be read in full before the
novelty of the objective is stated.

## 3. Decisions the theory or a units argument fixes

1. Posterior: fixed sigma, added once to the encoder output; the predictor reads
   the sampled latents. Reason: it makes h(s_t | x_t) a constant, which is what
   reduces the objective to Section 2, and it gives the entropy estimate its
   exact kernel. A learned posterior variance does not close the gap in
   statement B of the notation note either: the encoder used in that proof (the
   law of the latent given the state) is a mixture over observation noise and is
   Gaussian under neither choice. So the learned variance is an ablation, not the
   default.
2. Transition prior: a density with a tractable log-likelihood, conditioned on H
   past sampled latents and actions. Default family: diagonal Gaussian with
   predicted mean and log-variance. The per-frame encoder with a predictor that
   reads a short history is the "short window" of the readability assumption
   (velocity is a function of two successive latents).
3. beta = 1.1 (lambda = 0.1). The one coefficient the principle leaves open
   within (1, about 1.5); it sets how predictable a variable must be to be kept
   (share of variance predictable one step ahead above about 0.2 at 1.1). It is
   the only searched knob: 1.0, 1.05, 1.1, 1.3.
4. gamma = 1 per frame that has a forecast. gamma and sigma are one knob: the
   best standard deviation of exactly predictable content is
   sqrt(1/gamma - sigma^2), so only the ratio to sigma matters. gamma = 1 puts
   the latent's scale at 1 and leaves sigma as the knob. This replaces
   "beta_0 = beta (T - 1) on the first frame": in expectation the two agree up to
   the factor beta, and applying the term to every scored frame uses all the
   data and does not depend on the window length.
5. sigma = 0.1: with unit scale, one latent dimension resolves about 10 levels.
   Carried over from the anchored-state models, which planned at this value.
6. Entropy and NLL are computed on the same frames (those with a forecast).
   Otherwise observation noise is rewarded on frames where it is not charged.
7. No normalisation layer on the encoder's output (no batch or layer norm on
   the latent). A normalised output cannot fall below the noise, so a dimension
   could never switch off. The output is initialised near unit variance per
   dimension, so every dimension starts in use and unused ones are driven down
   (a dimension that starts far below sigma gives the predictor nothing to
   read).
8. No EMA, no stop-gradient in the loss that shapes the encoder, no augmentation,
   no pretrained weights (standing project rules).

## 4. The one term the theory does not fix: the estimate of h(s_t)

A distribution-free lower bound on mutual information from N samples cannot
exceed ln N (McAllester and Stratos 2018). So an estimator is either capped or
assumes a shape.

A. Mixture of the batch's posteriors (contrastive; lower bound).

    h_hat = - mean_i log (1/N) sum_j N(s_i; m_j, sigma^2 I)

- It is InfoNCE for I(x_t; s_t) with the optimal critic known in closed form, so
  nothing is learned in it and the bound holds whatever the predictor does. The
  logits are -||s_i - m_j||^2 / (2 sigma^2); sigma is the temperature.
- Published relatives: the pairwise mixture-entropy estimators of Kolchinsky and
  Tracey 2017 and the nonlinear information bottleneck of Kolchinsky, Tracey and
  Wolpert 2019 (from memory, not re-read); alignment and uniformity (Wang and
  Isola 2020), here with temperature and weight set by the noise.
- Weakness: the cap. Once every batch latent is distinguishable at the noise
  scale the term has no gradient, and the other two terms shrink the latent
  until neighbours in the batch are a few sigma apart. The state is then held at
  about ln N nats in total. For a scene with 6 state numbers and N = 1,024 that
  is about 1.2 nats (3 levels) per number, against 2.3 nats (10 levels) that the
  N(0, I) term allows. A low ratio of signal to noise matters for rollouts: a
  predictor trained on inputs whose noise is half the signal's standard
  deviation learns forecasts that contract toward the data mean (in the linear
  Gaussian case by 0.8 per step at ratio 2, 0.99 at ratio 10; Section 8). This is
  an estimate, not a measurement.
- Variant A': the mixture of the batch's transition priors in place of the
  posteriors (the "forecast must pick its true next latent" form). The cap then
  binds only on the predictive part I(s_t; c_t); the estimate depends on the
  predictor.
- Batch composition decides what the cap is spent on. With one frame per
  recording, "which recording" can use the whole ln N and nothing rewards the
  moment within a recording. Default: R recordings by F frames each, pooled
  (for example 32 by 32). The split estimate (between recordings plus within a
  recording, chain rule) is the variant if the pooled one drops within-recording
  content. Candidates nearest in latent space stay withdrawn.

B. Gaussian closed form (the spread family; upper bound).

    h_hat = 0.5 * logdet(Cov(m) + sigma^2 I)

- No cap, cheap, and equal to the entropy when the latent is Gaussian. It is the
  coding rate of rate-reduction objectives (Yu et al. 2020, from memory) and the
  same family as the minimum-variance term of the content-and-geometry paper:
  the variance floor is a per-dimension, thresholded version without the noise.
- Weakness: it is an upper bound, so the encoder can be credited for entropy it
  does not have. Two tight clusters at plus and minus 1 are credited 2.3 nats and
  hold ln 2. Decorrelated nonlinear copies of a kept variable are credited in
  full, so spare dimensions can fill with transformed copies of state (not with
  observation noise, which still pays lambda per nat and the scale term).

Both are consistent with the claims as stated (kept content independent of the
state's size; no observation noise). They are expected to differ in the number of
dimensions in use, in the ratio of signal to noise of the kept dimensions, and in
sensitivity to batch size. The first test runs A, A' and B.

Named diagnostics that decide between them: the standard deviation of each latent
dimension divided by sigma; the kept content as N goes 256, 1,024, 4,096; the
contraction of a k-step rollout started from a clean latent.

## 5. Where each remaining branch goes

- Pixel decoder. Not in the method. Two uses remain. (i) One arm of the first
  test: E log p(x_t | forecast) as the estimate of the predictive information,
  which has no cap and scores the forecast against the frame, so it cannot settle
  on a coarse latent that is closed under prediction. (ii) A decoder trained on
  the frozen latent, with no gradient into the encoder, for inspecting what the
  latent holds and for generation. The rollout renderer stays conceded as a
  contribution (4 Dec).
- Sparse update. A family for the transition prior, in the same NLL term: per
  dimension, a mixture of "copy" (centred at the previous sampled latent) and
  "change" (predicted mean and variance), with a predicted mixing probability.

      log p(s_t,k | c) = logaddexp( log pi_k + log N(s_t,k; s_{t-1},k, 2 sigma^2),
                                    log(1 - pi_k) + log N(s_t,k; mu_k, sigma_k^2) )

  A copied dimension costs almost nothing and a changed one costs its
  log-likelihood, so no separate penalty or budget of k changed dimensions is
  needed. It does not change what the theory says is kept (the first level of
  identification). Its job is the second level: the encoder lowers the NLL by
  choosing coordinates in which few dimensions change per step. It enters as the
  second experiment, after the first level is shown, as guidance of 1 Dec asked
  (kept separate unless shown to depend on each other).
- Absolute-value (Laplace) term in place of 0.5 ||m||^2. Candidate for
  identifying the number of state dimensions. Same slot, second experiment, no
  argument written yet.
- Generative predictor (a flow over the next latent). Another family for the same
  NLL term, for futures with several modes. Later.
- Multi-step rollouts. The loss that shapes the encoder stays one-step: charging
  k-step unpredictability would drop content that is predictable only one step
  ahead, which the theory counts as state. Rollout terms train the predictor
  alone, on detached latents. Off in the first test; an empirical option for
  planning.
- Planner cost. The NLL of the goal's latent under the rolled transition prior,
  the function the model was trained with.
- Dropped earlier and not reopened: the anchor frame and renderer as the method;
  fixed random features as targets; the hand-built geometric components; EMA and
  asymmetric encoders.

## 6. Implementation

Change set against the public JEPA baseline (LeWorldModel): same encoder,
predictor trunk, data and planner. (1) Remove the output normalisation of the
latent; (2) add the noise; (3) the predictor head outputs mean and log-variance;
(4) the loss below replaces the squared error and the Gaussian regulariser.

    def loss_fn(m, a, predictor, sigma=0.1, beta=1.1, est="mix"):
        # m: posterior means [B, T, d]; a: actions [B, T-1, da]
        s = m + sigma * torch.randn_like(m)
        mu, logvar = predictor(s[:, :-1], a)        # prior for frames 2..T
        tgt, ctr = s[:, 1:].flatten(0, 1), m[:, 1:].flatten(0, 1)
        mu, logvar = mu.flatten(0, 1), logvar.flatten(0, 1)

        nll = 0.5 * ((tgt - mu) ** 2 / logvar.exp() + logvar).sum(-1).mean()

        if est == "mix":                            # A: mixture of posteriors
            d2 = torch.cdist(tgt, ctr) ** 2
            ent = -(torch.logsumexp(-d2 / (2 * sigma ** 2), 1)
                    - math.log(len(ctr))).mean()
        elif est == "gauss":                        # B: Gaussian closed form
            cov = torch.cov(ctr.T) + sigma ** 2 * torch.eye(ctr.shape[1])
            ent = 0.5 * torch.logdet(cov)

        scale = 0.5 * (ctr ** 2).sum(-1).mean()
        return beta * nll - ent + scale

Constants common to all terms are dropped. Variant A' replaces `d2 / (2 sigma^2)`
by the Gaussian log-density of `tgt[i]` under prior j. The sparse family replaces
the `nll` line by the mixture of Section 5.

Reported for every run: the three terms; per dimension, the standard deviation of
m over sigma, and the count above 1; the mean predicted prior variance.

## 7. Order of work proposed

1. The CPU test of the state-size claim (manuscript, Section 5), with arms A, A',
   B, the decoder arm, a learned posterior variance, and the two existing rules
   (the Gaussian regulariser and the minimum-variance term); state sizes 8, 16,
   32; beta in {1.0, 1.05, 1.1, 1.3}; N in {256, 1,024, 4,096}. It decides the
   estimator and tests the claim. Needs approval.
2. In parallel, on paper: the full read of arXiv 2607.13612; statement C in
   full; the statement for the fixed-variance family.
3. The winner on PushT and TwoRoom inside the baseline's code, against the
   baseline and the content-and-geometry rebuild. Expectation on record: parity
   on the clean tasks, a difference with added observation noise and with a
   changed state size.
4. The sparse transition prior and the absolute-value term, as the second
   experiment.

## 8. One-number checks

One Gaussian latent dimension, sigma = 0.1, beta = 1.1, gamma = 1, Gaussian
entropy, forecast from the previous noisy latent (script run in this session, not
saved as a file; values to three digits).

- Content with no predictable part: loss -0.088 at scale 0, 0.072 at scale 0.3,
  0.642 at scale 1. Holding it at unit scale costs 0.73 nats more than not
  holding it.
- Content with predictable share of variance p: best scale 0 for p = 0.1 and
  0.21, 0.18 for p = 0.3, 0.28 for p = 0.5, 0.99 for p = 1.
- Cap of estimator A for 6 state numbers: ln N / 6 = 0.92, 1.16, 1.39, 1.85 nats
  per number at N = 256, 1,024, 4,096, 65,536; the N(0, I) term allows 2.30.
- Linear Gaussian shrink of a forecast per step at a ratio of signal to noise of
  2, 3, 5, 10: 0.80, 0.90, 0.96, 0.99.

## 9. Not verified

- The identities of Section 2 were derived on paper in this session and not
  checked by a second reader.
- The effect of the cap on the ratio of signal to noise and on rollouts is an
  estimate from the linear Gaussian case.
- Published relatives named in Section 4 are cited from memory.
- arXiv 2607.13612 has been read only as an abstract.

## 10. Addendum, same day: prior work verified, and three corrections

Source: `frontier/records/literature/2026-12-06-H-nearest-prior-work-to-the-one-loss-method.md`
(a background agent; papers read from arXiv source, with the level of reading
stated per paper).

Published, term by term.

- The objective's skeleton, a sequential ELBO with a mutual-information term in
  place of reconstruction and the KL to a learned transition prior kept: Dreamer
  v1's contrastive variant (arXiv 1912.01603), CVRL (2008.02430), and without
  reward Contrastive Active Inference (2110.10083). Recurrent posteriors with
  learned variance, learned critics, beta = 1 with free nats in Dreamer.
- Fixed noise on per-frame encodings, InfoNCE with the latent dynamics as critic,
  NLL of the next latent: PC3 (2003.01086; fixed transition variance) and TPC
  (2106.07156; learned transition variance, NLL weight 0.1, collapse reported
  above).
- Estimator A in general form: Poole et al. 2019; estimator B: CorInfoMax, the
  coding rate of MCR^2.
- Learned-variance NLL of the target embedding plus a KL to N(0, I): VJEPA
  (2601.14354), with an EMA target and no entropy term.
- The identity of Section 2(b): InfoVAE; Var-JEPA (2603.20111) and JEDI
  (2605.13013) state it for JEPAs and link it to SIGReg.
- arXiv 2607.13612 (main text read): writes "KL to the transition prior minus
  h(Z)" under a fixed-noise encoder as a reading of LeJEPA; no injected noise, no
  learned prior variance, no estimated entropy, no beta, no experiments; lists
  latents larger than the state as an open problem; calls log-determinant
  entropy proxies unsafe upper bounds and pairwise ones safe.

Not found: the three-term loss as a whole in a model with no decoder, reward, EMA
or stop-gradient; the theorem on observation noise for beta > 1; the latent-size
claim; any decoder-free model with the NLL weighted above the spreading term.

Corrections to this note.

1. Section 2(b) is not a new identity (see above).
2. "Constraint" in Section 2(b) is wrong for LeWorldModel, where SIGReg is a
   penalty of weight 0.1. What differs is what is weighed: a normality statistic
   on projections of noise-free embeddings there; here the KL of the
   noise-smoothed marginal, which has a floor at sigma, against an NLL weighted
   above it.
3. Section 3, item 3 called beta = 1.1 fixed up to a small sweep. Published
   decoder-free models use weights of 0.01 to 0.1 on the corresponding term and
   report collapse above. One-dimension derivation (this session, unchecked):
   for exactly predictable content at standard deviation a << sigma,

       L(a) - L(0) ~ lambda a^2 / (2 sigma^2) + a^2 / 2 - (1 + lambda) a^4 / (2 sigma^4),

   because the information two noisy copies share is of second order in
   a^2 / sigma^2. So zero is a local minimum for beta > 1 - sigma^2, and holding
   the content pays only above about a third of sigma (with a trained
   predictor). A latent that shrinks before the predictor has learned can stay
   at zero: the posterior collapse of variational autoencoders. The fixed noise
   bounds the NLL but does not remove this. The first test therefore adds
   beta in {0.1, 0.5} and a schedule that raises beta from 0.5 to 1.1 (KL
   annealing), and reports whether beta > 1 trains without the schedule.

The user's three kinds of sparsity, placed (not evaluated):

| Kind | Slot | Form |
|---|---|---|
| on the update | family of the transition prior | per dimension, mixture of copy and predicted change |
| on the number of active elements | the term on the latent's scale | sum_k abs(m_t,k) in place of 0.5 ||m_t||^2 |
| on interactions across time | dependency pattern of the predictor's mean | mu_k reads a masked s_{t-1}; penalty on the mask or on d mu / d s_{t-1} |

The pixel decoder in the framework: I(x_t; s_t) >= h(x_t) + E log p_phi(x_t | s_t),
so a decoder is a third estimator of the same term, and with it the loss is
-E log p_phi(x_t | s_t) + beta KL, the Dreamer or beta-VAE bound. It has no cap
and assumes no latent shape, and it must model every pixel, observation noise
included.

## 11. Addendum, same day: the decoder under the theory, beta as a constant, the three sparsities as one object

Answers given to the project lead's third message; all proposals, nothing run.

### 11.1 A pixel decoder and the exclusion of observation noise

Three cases.

(a) An ideal decoder (any conditional density of the frame given the latent).

    max_phi E ln p_phi(x_t | s_t) = -h(x_t | s_t) = I(x_t; s_t) - h(x_t)

The decoder-based objective then equals the decoder-free one up to a constant,
so every statement about maximisers carries over: for beta > 1 the latent holds
no observation noise. The decoder still has to model the noise's distribution
(where the dot can be); the latent does not have to hold its value.

(b) A decoder of restricted form on the frame's own latent, for example a
Gaussian with a fixed pixel variance tau^2 (squared pixel error).

    E ln p_phi(x_t | s_t) = -E ||x_t - xhat_phi(s_t)||^2 / (2 tau^2) + const

The gap of the bound, KL(p(x_t | s_t) || p_phi(x_t | s_t)), now depends on the
encoder: it shrinks when the latent holds the noise's value, because the decoder
can then draw it. Holding the dot is rewarded by the pixel error it removes over
2 tau^2 and charged beta times the information used, so it is kept when

    (pixel error removed by drawing it) / (2 tau^2)  >  beta * (information used to hold it).

The left side counts pixels and the right side counts information, so the
outcome depends on the area and contrast of the content and on tau, not on
predictability. No single beta fits all content: a value large enough to exclude
observation noise that covers many pixels also drops state that covers few and
is only partly predictable. Published record consistent with this (as reported
in the TPC paper, figures only; literature note D): on six control tasks with
natural-video backgrounds the reconstruction-based Dreamer fails on all six,
while decoder-free models work; on clean tasks Dreamer v1 reports the reverse.

(c) A decoder that reads only the forecast, shat_t ~ p_theta(. | s_{t-1}, a_{t-1}).

    E ln p_phi(x_t | shat_t) <= I(x_t; s_{t-1}, a_{t-1}) - h(x_t)

The reward is the information the past has about the frame. Memoryless
observation noise cannot raise it whatever the decoder's form, so it is excluded
for any positive weight on the KL. What remains of the pixel pricing applies to
state: a state variable that covers few pixels earns little. This is the design
the project ran before December (PushT about 90 percent in the anchored models);
its nearest published relatives are in literature note C, and on 4 Dec it was
judged too close to reconstruction-based world models to be the contribution.

Judgment: the decoder-based version is not flawed for world modelling and is
the right tool when frames are clean or generation is wanted; under observation
noise its guarantee needs an ideal decoder or case (c). As a method it is the
Dreamer family (own latent) or the project's earlier design (forecast); neither
is proposed as the contribution. Proposed role: two arms of the first test, (b)
and (c), which would show the pixel pricing next to the decoder-free estimators.

### 11.2 beta as a constant

Per the project lead (GUIDANCE.md, 2026-12-06): in the theory beta is a constant
with beta > 1, written lambda = beta - 1 > 0; every statement is for all such
values (no observation noise for every lambda > 0; sufficiency as lambda falls to
0). Its value is a hyperparameter chosen by a sweep in the experiments. Section
3, item 3 is read accordingly: 1.1 is only the first value tried. Its meaning for
the reader: the share of a variable's variance that must be predictable for the
variable to be kept rises with beta.

### 11.3 The three kinds of sparsity as patterns of one function

Write the transition prior's mean as copy plus predicted change:

    mu_theta(s_{t-1}, a_{t-1}) = s_{t-1} + Delta_theta(s_{t-1}, a_{t-1})

- On the update: Delta_k = 0 at step t for most k (few outputs are non-zero at
  each step).
- On interactions across time: d Delta_k / d s_{t-1,j} = 0 for all t for most
  pairs (k, j), and likewise for action inputs (each output reads few inputs).
- On the number of active elements: for some k, Delta_k = 0 and
  d Delta_j / d s_{t-1,k} = 0 for all j and t, with m_t,k = 0 (a coordinate that
  is never an output and never an input).

So the three are three groupings of the zeros of one object, the predicted
change and its dependence on its inputs. They are logically independent
assumptions and not independent as regularisers:

- update-sparse and interaction-dense: one object moves per step, and its motion
  depends on all the others;
- interaction-sparse and update-dense: many independent pendulums, all moving at
  every step, each depending only on itself;
- a coordinate that duplicates another raises both counts (two outputs change
  together), so a factorised sparse prior also presses toward fewer coordinates.

One family covers the first two inside the NLL term, with no change to the
other terms:

    p(s_t,k | .) = pi_tk N(s_t,k; s_{t-1},k, 2 sigma^2)
                 + (1 - pi_tk) N(s_t,k; s_{t-1},k + Delta_k(M_k * [s_{t-1}, a_{t-1}]), v_tk)

with a predicted gate pi_tk and a mask M_k whose size is penalised. A component
that changes at every step sets pi near 0 and pays as under the Gaussian prior,
which avoids the failure recorded on 1 Dec for an absolute-value price on change
(small motion at every step cost more than rare jumps and the agent was
dropped). The third kind stays in the scale term (absolute value).

Levels: sparsity on the update and on interactions choose coordinates inside the
state (component level; they presuppose a complete, noise-free state). Sparsity
on the number of active elements is a statement about the state as a whole (its
dimension), so it completes the first level and is not a component-level prior.

In parallel with the first test, without depending on it: a study on a state
given by construction. Take a simulated state z_t with known components, apply
a known invertible mixing m_t = h(z_t), and train only the transition prior and
an invertible map on m_t with the sparse family. It asks whether the components
are recovered from a complete entangled state, which is the component-level
question alone. CPU only. From pixels, the sparse family is added after the
first level is shown.

Not verified: the relatives named for these priors (mechanism sparsity,
Lachapelle et al.; sparse temporal changes, Klindt et al.) are cited from
memory; whether the consolidated family or the grouping view is published was
not searched.

## 12. Addendum, same day: the forecast-only decoder as a method arm; sparsity and the exclusion of noise

Answers to the project lead's fourth message; proposals, nothing run.

### 12.1 A statement for the forecast-only decoder (case (c) of 11.1)

Objective, with c_t = (s_{t-1}, a_{t-1}) and shat_t ~ p_theta(. | c_t):

    J_C(q) = E ln p_phi(x_t | shat_t) - beta KL(q(s_t | x_t) || p_theta(s_t | c_t)).

Statement (derived in this session, not checked by a second reader). Assume the
setting of the notation note: z_t = phi(x_t); observation noise independent
across time given the state; actions independent of the observation noise given
the state; the transition prior equal to the true conditional law of s_t given
c_t. Let q°(s | x) be the law of s given z = phi(x). Then for every decoder
family and every beta > 0,

    J_C(q°) = J_C(q) + beta I(x_t; s_t | z_t),

so every maximiser satisfies I(x_t; s_t | z_t) = 0.

Proof. (i) The joint law of (z_{1:T}, s_{1:T}, a_{1:T}) is the same under q and
q°, so the conditional law of s_t given c_t is the same, and so is the law of
(c_t, shat_t). (ii) Given (z_{t-1}, a_{t-1}), the frame x_t = g(z_t, n_t) is
independent of n_{t-1}, hence of s_{t-1} beyond z_{t-1}; so the joint law of
(c_t, x_t), and with it the joint law of (shat_t, x_t), is the same under q and
q°. The best value of E ln p_phi(x_t | shat_t) over any family of decoders is a
function of that joint law only, so the first term is unchanged. (iii) With the
optimal prior the expected KL is I(s_t; x_t | c_t) = I(x_t; s_t) - I(s_t; c_t);
the second part is unchanged by (i), and I(x_t; s_t) = I(z_t; s_t) +
I(x_t; s_t | z_t) falls to I(z_t; s_t) under q°. QED.

Compared with statement B of the notation note (the decoder-free form): any
beta > 0 in place of beta > 1; any decoder family in place of exact information
terms for the reward; the same restriction that q° is not Gaussian with fixed
variance. The reward is the information the forecast has about the next frame,
which is the object of statement A (the minimal sufficient statistic of the
frame for the next frame), so there is no self-reference and no coarse latent
closed under prediction can satisfy it. Not shown: sufficiency (the forecast
sample is a lossy function of c_t when the transition is random); actions that
depend on the observation noise; noise with memory.

Prior work on record for this form (literature note C, 3 Dec, about ten
searches): the combination was not found. Nearest: E2C (arXiv 1506.07365)
decodes the next frame from the predicted latent and has a KL between the
forecast and the next encoding, and also reconstructs the current frame from
its own latent, which is the term of case (b); Chiappa et al. 2017 decode only
from states that have not seen the frame, with no latent term; RDR (arXiv
2608.25017) decodes rollouts and keeps self-reconstruction and an EMA target.
The statement above was not searched.

Project record for this form: the anchored models of October and November
reached about 90 percent of PushT goals; on TwoRoom the latent stayed unused
(2 to 4 percent of goals), in a design whose generator also received an earlier
raw frame; rolled latents left the encoder's distribution in 64 of 64 cases.
The version without the raw frame (idea 3 of 29 Nov) was never run.

Revised judgment: case (c) is worth a full arm, with this statement, and not
only a comparison. Case (b) stays the comparison that shows pixel pricing.
Open risk in the reading of the paper: a forecast-only decoder can be read as a
video-prediction model with a latent loss (raised on 4 Dec); the statement and
the noise experiment are what would answer it.

### 12.2 Can sparsity on updates and interactions exclude the dot?

Not the dot. Under the family of 11.3 the NLL of a component that changes is

    0.5 [ (s_t,k - s_{t-1},k - Delta_k)^2 / v_t,k + ln v_t,k ].

The pusher and the dot both change at every step (pi near 0 for both), so
sparsity on the update does not tell them apart; a penalty on change presses
both out (the failure of 1 Dec). They differ in v: the pusher's change is
predicted and v is small, the dot's is not and v is its whole variance. That is
predictability, the base objective. Sparsity on interactions does not penalise
the dot either: a component with no inputs is the sparsest pattern there is.

In the language of the temporal graph, memoryless observation noise is a
component with no edge from the past and no edge to the future, and the
objective with beta > 1 removes exactly such components. So the graph gives a
check (no surviving component should be temporally isolated), not a second
mechanism. Using sparsity as the mechanism would mean writing the noise into
its own coordinates first and pruning them, which needs noise that can be
recovered from the frame, the assumption the formulation avoids.

Where sparse interactions do act at the level of the state: noise with memory
(a background video). It is predictable from its own past, so the objective
keeps it. It can be told from the state only by structure: no path from the
action to it, and no path from it to anything the action can reach (the
exogenous part in the sense of Efroni et al. 2022, cited from memory). A mask
that includes action inputs would expose this. Whether such content is dropped
is a choice of target (what bears on the future, or what bears on what actions
can change).

Correction to 11.3: sparsity on interactions is component-level, and with
action inputs in the mask it also has this state-level use.

Addition to the isolated study of 11.3: two extra coordinates in the simulated
vector, one memoryless noise and one independent random walk that actions do not
affect. Expected: the sparse family writes each into its own coordinate; neither
sparsity pattern removes the first; the mask marks the second as unreachable
from the action.
