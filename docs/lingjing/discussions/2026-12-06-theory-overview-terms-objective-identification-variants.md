# The theory in one place: terms, the objective, what it identifies, and the variants (2026-12-06)

Why this note exists. The earlier notes of this series used "latent" for the model's
output, "state" sometimes for the ground truth and sometimes for the model's output,
introduced a "statistic" without saying that nobody computes it, and spoke of "the
policy" without saying which one. This note fixes the terms, restates the whole
theory in the order of the paper's plan, and marks the standing of every statement.
Proofs are in `2026-12-06-theory-framework-sufficient-statistic-and-latent-model-identification.md`
(called "the proof note" below; where it says "latent" it means the representation).
The full documentation of the theory, with every statement and proof in the terms
of this note, is `2026-12-07-theory-session-full-documentation.md`.

Plan of the paper, as set by the project lead on 6 December:

- Part A. The world-modelling objective of a JEPA, formalised, with its
  identification theory.
- Part B. The variants of the objective (the empirical arms), each understood
  theoretically.
- Part C. Evidence that all variants work, which supports Part A, and that each is
  favoured in a different scenario, which supports Part B. (Run by the
  method-design session.)

Running example: a pusher (2 numbers) pushes a block (position and angle, 3
numbers). In every frame a dot is redrawn at a random place. Optionally the camera
blurs the moving block.

## 1. Terms, fixed

    frame                    x_t    what the camera recorded
    true state               z_t    the ground truth: the 5 numbers. Never observed.
                                    (The "latent variables" of causal representation learning.)
    representation           s_t    the model's output for frame x_t. Learned. Not ground truth.
    target representation    τ_t    defined by the world, not by the model; nobody computes it.
                                    Everything in frame x_t that bears on the true state, nothing else.
    frame-specific noise     u_t    the rest of the frame: the dot.
    data-collection policy   π      whoever chose the actions in the training data
                                    (a person, a script, an earlier controller).
    predictor                p_θ    the model's distribution for the next representation given
                                    past representations and actions (the transition prior).

The target representation, precisely:

    τ_t = T(x_t)   with   p(z_t | x_t) = p(z_t | τ_t),   and T the coarsest such function.

Its standard name is the minimal sufficient statistic of the frame for the true
state. In words: two frames have the same target representation exactly when they
say the same thing about the true state. It is the identification target, in the
role the true latent variables play in causal representation learning. The claim
of the theory is

    s_t = h(τ_t)   for a one-to-one h.

- Sharp frames with a dot: the frame determines the true state, so τ_t is z_t
  itself and the claim reads s_t = h(z_t), the usual identification statement.
- Blurred frames with a dot: no function of one frame returns z_t. The most a
  per-frame encoder can hold is the blurred block, and that is τ_t. The true state
  is then recovered at the level of its law (Section 2.3, result A3).

Not used any more: "latent" or "hidden state" for the representation; "memory".
"Memory" only meant that the data-collection policy's action may depend on earlier
frames as well as on the current one. The setting below allows that from the start.

## 2. Part A: the objective and what it identifies

### 2.1 Setting

    z_{t+1} ~ P(· | z_t, a_t)                 the true state moves, with noise of its own
    x_t ~ P(· | z_t)                          a frame is a noisy observation; any noise law
    a_t ~ π(· | x_1..x_t, a_1..a_{t-1})       the action was chosen from what had been recorded so far

In words: nothing is assumed about the form of the observation noise (not additive,
not Gaussian, it may depend on the state). The data-collection policy may be
anything that looked at the recorded frames: random actions, a script, a person
watching the camera, a pixel controller. It existed before the model, so it never
read the representation. The one case outside this setting is a collector that saw
more than the camera recorded (a script reading the simulator while the frame is
blurred); see 2.4.

### 2.2 The objective

    maximise   I(x_t; s_t)  −  β · KL( q(s_t | x_t) ‖ p_θ(s_t | s_{<t}, a_{<t}) ),      β > 1.

In words: the representation should tell as much as possible about its frame
(first term), and pay β for every nat that the predictor could not have forecast
from the past (second term). Content that the past predicts is nearly free. Content
that nothing predicts costs more than it earns. With λ = β − 1 the same objective
reads I(s_t; past) − λ I(s_t; x_t | past): predictive information, minus a small
multiple of what the representation takes from the frame beyond it.

### 2.3 What it identifies

A1. The representation equals the target representation.

    (remove)   at a maximiser, for every β > 1:   I(s_t; x_t | τ_t) = 0
    (keep)     as β ↓ 1:   s_t retains all of τ_t

In words: the representation of a maximiser holds none of the frame-specific noise,
and loses nothing of what the frame says about the true state as β approaches 1.
With the dot and the blur: it holds the blurred block and nothing of the dot.
Standing: (remove) is proved for encoders with unrestricted noise of their own, and
for a data-collection policy that did not react to frame-specific noise (2.4);
(keep) is proved with a bound for each β when the predictor reads one step back,
and needs a condition of the Hu and Schennach type (the past frames distinguish
different beliefs about the state) for "all of τ_t". Proof note, Sections 2 to 4.

A2. The predictor answers "what if another action".

    if τ_t is a function of s_t for every t:
    p(s_{t+1} | s_{≤t}, a_{≤t})  is the same under every data-collection policy of 2.1

In words: a predictor trained on representations that hold their targets gives the
law of the next representation under an action set from outside, although the
actions in the data were chosen by looking at the frames. Standing: proved; an
exact enumeration agrees to 3e-15. Proof note, Section 9.2.

A3. The true state's transition law, when no frame shows the state.

    from the law of (s_{t-1}, s_t, s_{t+1}) and the actions:
    p(s | z),  P(z_{t+1} | z_t, a_t),  p(z_t),  and the number of state variables
    are determined up to a smooth one-to-one relabelling of z

In words: under blur the representations are noisy readings of the true state.
Three consecutive readings identify how the true state itself moves under each
action. Standing: the decomposition is the published theorem of Hu and Schennach
applied to representations; proved here are the smoothness of the relabelling, the
dimension, and the reduction to actions set from outside when the collector varied
its actions. Proof note, Sections 5 and 9.3.

### 2.4 The data-collection policy, in general

Three statements. The first two hold for every collector of 2.1.

G1. A frame's noise cannot be forecast.

    x_t ⟂ (x_{<t}, a_{<t}) | τ_t

In words: whatever the collector did, the only part of frame t that the past says
anything about is its target representation. The dot at time t was drawn after the
past was fixed. So as a thing to be predicted, noise never earns anything.
Standing: proved (three lines: the frame depends on the past only through the true
state, and on the true state only through τ_t).

G2. The belief about the true state does not depend on the collector.

    P(z_t | x_{≤t}, a_{<t}) = B_t(τ_{≤t}, a_{<t}),   the same B_t for every collector

In words: what frames and actions say about the true state passes through the
targets and the actions, by one formula. A collector's reaction to the dot is its
private coin. This is what gives A2. Standing: proved.

G3. Where the guarantee needs a condition, and how to remove the condition.

If the collector reacted to frame-specific noise, the representation can gain by
storing that noise. Example (exact computation, `.tmp/identifiability-20261205/collector_reads_noise.py`):
the frame shows a state bit b and a noise bit u (u = 1 in 20 percent of frames).
The collector takes action 1 exactly when u = 1, and action 1 copies b into the
next state. An encoder that stores b only when u = 1 predicts as well as one that
always stores b (0.139 nats) and pays less (0.83 against 1.39 nats), so at
β = 1.1 it scores 0.069 against 0.014. Its predictor has learned "after action 1,
the next state equals what I stored". Under a new policy that always takes
action 1 it is right in 60 percent of cases; the encoder that stores b is right in
all. With actions set independently of the frame the order reverses (−0.079
against 0.014). (Here the collector is deterministic given the frame, so no method
can separate the action's effect from the noise bit's; the remedy below is for a
collector that follows the noise only most of the time.)

So:

    (a)  if the collector's actions depend on the frames only through their targets
         (random actions, scripts, a person reacting to the scene, a controller that
         acts on the model's own representation), A1 holds as stated;
    (b)  otherwise A1 can fail, and with it A2;
    (c)  remedy: weight the term of the objective at time t by
             w = p_0(a_{t-1}) / π(a_{t-1} | x_{≤t-1}, a_{<t-1}),
         with p_0 any fixed law of actions. Under the weighted data the action is
         independent of the frames, so (a) applies.

In words for (c): the collector read nothing but recorded frames, so its action
probabilities can be estimated from the data (a model that predicts the recorded
action from the frames) and divided out. It needs the collector to have varied its
actions in every situation; a deterministic controller cannot be corrected by any
method. One weight per term suffices when the predictor reads one step back; a
predictor that reads k steps back needs the product of k weights. Standing: (a)
proved; (b) by the example; (c) argued in a few lines, not checked by a second
reader. Decision of the project lead (7 December): the weights stay in the theory,
with one synthetic test that is nice to have and may be skipped if it fails.
Prior work (30 lookups, late on 6 December): the mechanism of (b) is
published for models that do not carry what the policy read (Rezende et al., arXiv
2002.02836; Ortega et al., arXiv 2110.10819; Suau et al., arXiv 2306.02419), and
weights of this kind are published for sequence prediction and environment models
(Lim et al. 2018; arXiv 2206.04890). Not found: the statement for a representation
learned under an information trade-off, the weights inside such an objective with
its guarantee, and G1.

A collector that saw more than the camera recorded (2.1, last sentence) is not
covered by G2: its actions are then a second observation of the true state and
have to be modelled as such. When frames determine the state this case does not
arise.

## 3. Part B: the variants and what the theory says about each

### 3.1 One statement for all variants

Every variant has the form

    J(q) = R(q) − β · KL( q(s_t | x_t) ‖ p_θ(s_t | s_{<t}, a_{<t}) )

and differs in the information term R. Let q° be the encoder q applied after the
frame's noise has been redrawn, and

    κ_R = sup_q  [ R(q) − R(q°) ] / I_q(s_t; x_t | τ_t)

In words: κ_R is the most that R can gain per nat of frame-specific noise held in
the representation.

    J(q°) − J(q) ≥ (β − κ_R) · I_q(s_t; x_t | τ_t)

In words: whenever β is larger than what the information term pays for noise, a
maximiser's representation holds no frame-specific noise. Standing: proved for
encoders with unrestricted noise of their own (proof note, 12.1), for a collector
of type (a) of 2.4 or with the weights of (c). For the encoder
all variants use, a Gaussian with fixed variance around a learned mean, it is
proved only for noise that is added to the mean (proof note, 12.3).

### 3.2 The variants

V1. Contrastive estimate of I(x_t; s_t), from N samples.
- Noise: for the exact term κ = 1, so noise is excluded for β > 1.
- Keeps a component c of the state when its predictable share
  (H_c − H_c^inn)/H_c exceeds λ/(1+λ), whatever its size in pixels. Here H_c is the
  component's entropy and H_c^inn = H(c_t | c_{t-1}) the part the past does not
  predict.
- Assumes no shape for the representation, but cannot register more than ln N nats
  (6.93 for N = 1024).
- Predicted to do best on content that is discrete or multi-modal and of small
  total entropy. Predicted to fail when the state content exceeds ln N: components
  beyond the cap earn nothing and are dropped.

V2. Gaussian closed form, 0.5 logdet(I + Cov(m)/σ²), for I(x_t; s_t).
- Noise: an independent noise dimension is excluded for β > 1.
- No cap. Exact when the representations are jointly Gaussian. Otherwise it keeps a
  dimension by the correlation r of its consecutive values, not by entropies.
- Predicted to do best on continuous content of large entropy (positions at fine
  resolution, many objects). Predicted to differ from V1 on content that is far
  from Gaussian: at β = 1.1 a binary component that flips with probability 0.30 is
  kept by the exact rule (limit 0.324) and dropped by this form (limit 0.250).

V3. A decoder shown only the predictor's forecast (the generative variant).
- Noise: κ = 0. Excluded for every β > 0 and every decoder, because no forecast
  can know where the dot will land.
- Keeps a component when (V_c − V_c^res)/(2σ_x²) > β H_c^inn for a squared-error
  decoder with pixel variance σ_x²: V_c is the component's pixel variance and
  V_c^res what remains of it given what the decoder is shown. Content that moves
  deterministically is always kept.
- Predicted to do best when the state is large in pixels and predictable, when
  frame-specific noise is heavy, and when a generator of frames is wanted.
  Predicted to fail on state that is small in pixels and partly random.

V4. A decoder on the frame's own representation (for comparison only).
- Noise: κ is what the decoder's log-likelihood gains per nat of noise held in the
  representation. For a squared-error decoder with pixel variance σ_x² and a dot of
  n pixels and contrast Δ at one of K places, κ = nΔ²(1 − 1/K)/(2σ_x² ln K), and the
  dot is excluded only when β exceeds it.
- With a decoder that can represent any law of the frame, κ = 1 and V4 has the
  same maximisers as the exact objective (a published identity).
- Predicted to fail when frame-specific noise covers many pixels.

General form of V4's threshold (added 7 December; full documentation,
Proposition 4.3). For a squared-error decoder with pixel variance σ_x² and noise
that is independent of the state,

    V4 excludes the noise  ⟺  β > −D_n′(0) / (2σ_x²),

where D_n(r) is the smallest squared pixel error with which the noise's image can
be redrawn from r nats. In words: β must exceed the pixel error that the first nat
about the noise saves, over twice the decoder's pixel variance. It is a property
of the data (for a dot at many places, nΔ²(1 − 1/K)/(2σ_x² ln K); for Gaussian
pixel noise, its largest variance over σ_x²), whereas the thresholds of V1, V2 and
V3 are 1, 1 and 0 for every data set. Since the same β prices the state, V4 holds
exactly the state only in a window whose two ends depend on the data; V3 and the
exact decoder-free objective are right for some β on every world of the simplified
class (full documentation, Proposition 4.6). So the regime in which V4 is
favoured is frames with little noise, which is not the regime of real video; this
is the theory's account of why reconstruction-based world models can fail and why
the decoder on the forecast and the decoder-free variants should not.

Standing of 3.2: the noise lines follow from 3.1. The keep rules are calculations
in a simplified world of independent discrete components drawn in separate regions
(proof note, 10.4 and 12.4). The effect of the cap in V1 and the rule for V2 are
readings with a small computation behind them, not theorems (proof note, 12.2).

## 4. Part C: what the experiments would have to show

For Part A: every variant excludes the dot and keeps the 5 numbers, on sharp frames
with a dot.

For Part B: one scenario per prediction.

    scenario                                              predicted
    state content above ln N nats                         V2, V3 hold; V1 loses content
    a binary component flipping with probability 0.30     V1 keeps it; V2 drops it (β = 1.1)
    a state variable small in pixels and partly random    V1, V2 keep it; V3 drops it
    a large flickering region unrelated to the state      V1, V2, V3 exclude it; V4 keeps it
    a collector that follows the dot in most steps        without weights: the dot is stored and
                                                          new actions are mispredicted;
                                                          with the weights of G3 (c): neither

## 5. Standing and nearest published work, statement by statement

    A1 remove            proved (unrestricted encoder noise); published for a fixed external
                         target: Armstrong, arXiv 2604.26744
    A1 keep              bound proved for one step back; limit under completeness outlined
    A2, G2               proved; assembled from classical pieces (belief state, factorisation,
                         sequential ignorability)
    A3                   published decomposition (Hu and Schennach 2008; vector case arXiv
                         2510.18310; feedback with a scalar state: Hu and Shum 2012); smoothness,
                         dimension and the reduction from feedback data proved here
    G1                   proved; not found in 30 lookups
    G3 (b), (c)          example computed; remedy argued. Mechanism published (Rezende et al.
                         2020; Ortega et al. 2021; Suau et al. 2023); weights published for
                         sequence prediction (Lim et al. 2018); not found for a representation
                         learned under an information trade-off
    3.1                  proved (unrestricted encoder noise); additive noise only for the
                         fixed-variance encoder
    V4 identity          published (Poole et al. 2019; Alemi et al. 2018; Dreamer, Appendix B)
    keep rules           simplified world; the direction is published for linear models without
                         time (Van Assel et al., arXiv 2505.12477)

No proof here has been read by a second person or agent.

## 6. Open

- 3.1 for the fixed-variance encoder beyond noise added to the mean.
- The cap of V1 and the rule of V2 as theorems.
- The keep rules outside the simplified world.
- G3 (c) for predictors that read many steps back; a collector that saw more than
  the camera recorded.
- A second reader for every proof.
