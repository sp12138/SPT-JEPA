# Theory of a JEPA world model under arbitrary observation noise: full documentation of the theory session (2026-12-07)

This is the complete account of the theory worked out in the theory session between
5 and 7 December 2026: every definition, statement and proof, in the terms fixed on
6 December and in the order of the paper's plan. It supersedes the wording of the
earlier notes of the series. The short version is
`2026-12-06-theory-overview-terms-objective-identification-variants.md`. The note
`2026-12-06-theory-framework-sufficient-statistic-and-latent-model-identification.md`
is the working record in which the results accumulated, in older terms; Section 10
maps the numbering.

Every statement is given as a formula and in words, with its standing: proved (a
proof is written here), outlined (the argument is given, steps are missing),
calculation (exact in a simplified world), reading (argued, not proved), or
published (cited, not claimed). No proof here has been read by a second person or
agent.

Plan of the paper (project lead, 6 December):

- Part A. The world-modelling objective of a JEPA, formalised, with its
  identification theory. (Section 3.)
- Part B. The variants of the objective, each understood theoretically, with the
  data regime in which each is favoured. (Section 4.)
- Part C. Evidence that all variants work, which supports Part A, and that each is
  favoured in a different regime, which supports Part B. Run by the method-design
  session. (Section 5.)

Contents: 1 Terms. 2 Setting. 3 Part A. 4 Part B. 5 Part C. 6 Standing and prior
work. 7 Open points. 8 Decisions of the project lead. 9 Corrections made during the
session. 10 Numbering in the working record.

Running example: a pusher (2 numbers) pushes a block (position and angle, 3
numbers). In every frame a dot is redrawn at a random place. Optionally the camera
blurs the moving block.

## 1. Terms

    frame                    x_t    what the camera recorded
    true state               z_t    the ground truth: the 5 numbers. Never observed.
                                    (The latent variables of causal representation learning.)
    representation           s_t    the model's output for frame x_t. Learned. Not ground truth.
    target representation    τ_t    fixed by the world, not by the model; nobody computes it.
                                    Everything in frame x_t that bears on the true state, nothing else.
    frame-specific noise            the rest of the frame once τ_t is taken out: the dot.
    data-collection policy   π      whoever chose the actions in the training data
                                    (a person, a script, an earlier controller); "the collector".
    encoder                  q      q(s_t | x_t), the law of the representation given the frame
    predictor                p_θ    p_θ(s_t | past), the model's law of the next representation given
                                    past representations and actions (the transition prior)
    past                            s_1..s_{t-1}, a_1..a_{t-1}  (or the last step only, where said)

Definition (target representation).

    τ_t = T(x_t),   with   p(z_t | x_t) = p(z_t | τ_t),   T the coarsest such function.

In words: two frames have the same target representation exactly when they say the
same thing about the true state. Its standard name is the minimal sufficient
statistic of the frame for the true state. Equivalently the emission factorises as

    p(x | z) = k(x) · ℓ(T(x), z),                                                    (1.1)

where k does not involve the state. It relates to the model's output as an estimand
relates to an estimate. The claim of the theory is

    s_t = h(τ_t)   for a one-to-one h.                                               (1.2)

- Sharp frames with a dot: the frame determines the true state, τ_t is z_t itself,
  and (1.2) reads s_t = h(z_t), the usual identification statement.
- Blurred frames with a dot: no function of one frame returns z_t. The most a
  per-frame encoder can hold is the blurred block, and that is τ_t.

Not used: "latent" or "hidden state" for the representation; "memory" (it only
meant that the collector's action may depend on earlier frames as well as the
current one, which the setting allows from the start).

## 2. Setting

    (S1)  z_{t+1} ~ P(· | z_t, a_t)                     the true state is a controlled Markov process
                                                        in R^n; n is not known to the model
    (S2)  x_t ~ P(· | z_t)                              a frame is a noisy observation of the state;
                                                        given z_t it is independent of everything earlier
    (S3)  a_t ~ π(· | x_1..x_t, a_1..a_{t-1})           the action was chosen from what had been
                                                        recorded so far, with randomness of the collector's own
    (S4)  s_t ~ q(· | x_t)                              the representation is drawn from its frame alone,
                                                        with randomness of the encoder's own

In words: nothing is assumed about the form of the observation noise. It need not
be additive or Gaussian, it may depend on the state, and the frame need not
determine the state. The collector may be anything that looked at the recorded
frames. It existed before the model, so it never read the representation; a policy
that acts on the model's own representation (a model that collects its own data)
is the special case in which the collector can only have used what the
representation kept.

From (S4), for W_t = everything other than x_t and s_t,

    s_t ⟂ W_t | x_t.                                                                 (2.1)

In words: once the frame is given, its representation is independent of the rest
of the video. This does not say that representations form a Markov chain; s_t and
s_{t-1} are dependent, through the true states.

Condition on the collector, used where stated:

    (a)   a_t ⟂ (x_1..x_t) | (τ_1..τ_t, a_1..a_{t-1})        for every t.

In words: the collector's actions depend on the frames only through their target
representations. It holds for random actions, scripts, a person who reacts to the
block and not to the dot, and a controller that acts on a representation which
satisfies (1.2). It fails for a pixel controller that reacts to the dot.

Lemma 2.1 (under (a) the rest of a frame is pure noise). Under (S1) to (S3) and
(a),

    x_t ⟂ W_t | τ_t.                                                                 (2.2)

Proof. By (1.1) and (a) the joint density of all states, frames and actions is

    p(z_1) Π_i k(x_i) ℓ(τ_i, z_i) Π_i π(a_i | τ_1..τ_i, a_1..a_{i-1}) Π_i P(z_{i+1} | z_i, a_i).

The frame x_t enters only through k(x_t) and through τ_t. Given τ_t it is therefore
independent of all other variables. With (2.1) the same holds with s_t removed
from W_t.

A collector outside (S3): one that saw more than the camera recorded (a script
reading the simulator while the frame is blurred). Its actions are then a second
observation of the true state. It is treated only in Theorem 3.9 (ii). When frames
determine the state it is a collector of type (a).

## 3. Part A: the objective and what it identifies

### 3.1 The objective

    maximise over q and θ:    I(x_t; s_t) − β · E KL( q(s_t | x_t) ‖ p_θ(s_t | past) ),     β > 1.     (3.1)

In words: the representation should say as much as possible about its frame, and
pay β for every nat that the predictor could not forecast from the past. The
block's position is largely forecast from the previous frame and the push, so
holding it is nearly free. The dot is never forecast, so with β > 1 holding it
costs more than it earns.

Identity 3.1 (two forms; proved). Write C_t for the past and λ = β − 1. Then

    E KL( q(s_t | x_t) ‖ p_θ(s_t | C_t) ) = I(s_t; x_t | C_t) + E KL( p(s_t | C_t) ‖ p_θ(s_t | C_t) ),     (3.2)
    I(s_t; x_t) = I(s_t; C_t) + I(s_t; x_t | C_t),                                                         (3.3)

so with the predictor at its optimum, p_θ(s_t | C_t) = p(s_t | C_t), the objective is

    J_λ(q) = I(s_t; C_t) − λ I(s_t; x_t | C_t) = (1 + λ) I(s_t; C_t) − λ I(s_t; x_t).                      (3.4)

Proof. By (2.1), p(s_t | x_t, C_t) = q(s_t | x_t), so
E log q(s_t | x_t)/p(s_t | C_t) = I(s_t; x_t | C_t); adding and subtracting
log p_θ gives (3.2). (3.3) is the chain rule for I(s_t; x_t, C_t) with
I(s_t; C_t | x_t) = 0.

In words: the objective is the predictive information between a representation and
its past, minus a small multiple λ of what the representation takes from its frame
beyond what the past predicts. It is a predictive information bottleneck. That
reading of JEPA objectives is published (arXiv 2605.13013).

Remark. Without a KL of the first representation of a sequence to a fixed prior,
the objective is unbounded in the scale of the representation (proved in the
working record of 6 December). The term is of the type Φ of Theorem 4.1 and does
not affect what follows.

### 3.2 What the representation does not hold (removal)

Theorem 3.2 (proved). Assume (S1) to (S4) and (a). For an encoder q let

    K(s | τ) = ∫ q(s | x) P(dx | T(x) = τ),        q°(s | x) = K(s | T(x)).

Then

    (i)    Law_{q°}(s_t, C_t) = Law_q(s_t, C_t),
    (ii)   I_{q°}(s_t; x_t) = I_q(s_t; x_t) − I_q(s_t; x_t | τ_t),
    (iii)  J_λ(q°) = J_λ(q) + λ I_q(s_t; x_t | τ_t).

Hence every maximiser of (3.4), for every λ > 0, satisfies I(s_t; x_t | τ_t) = 0.

In words: take any encoder. Build a second one that looks only at the target
representation of the frame and then imitates the first encoder on a frame with
that target and freshly drawn noise. The rest of the video cannot tell the two
encoders apart, so the predictive term is the same. The second encoder takes
nothing from the frame beyond its target, so the cost term is smaller by exactly
what the first took from the noise. With the dot: an encoder that writes the dot's
place into one of its numbers is beaten by the encoder that redraws the dot before
encoding, by λ times the information that number held about the dot.

Proof. (i) By (2.2) at times t and t − 1,

    p(x_t, x_{t-1} | τ_t, τ_{t-1}, a_{t-1}) = p(x_t | τ_t) p(x_{t-1} | τ_{t-1}).

With (2.1), under q,

    p(s_t, s_{t-1} | τ_t, τ_{t-1}, a_{t-1}) = K(s_t | τ_t) K(s_{t-1} | τ_{t-1}),

and under q° the same product holds by construction. The law of
(τ_t, τ_{t-1}, a_{t-1}) does not depend on the encoder. The same argument covers
any finite past. (ii) τ_t is a function of x_t, so
I(s_t; x_t) = I(s_t; τ_t) + I(s_t; x_t | τ_t); under q° the last term is 0 and the
channel from τ_t to s_t is the same K. (iii) Insert (i) and (ii) into (3.4).

Scope. The class of encoders must contain q° with q. The class of all encoders
with randomness of their own does. The class the experiments use, a Gaussian with
fixed variance around a learned mean, does not; see Proposition 4.8.

Remark (no model). Without (a), and without any model of the data, the same
theorem holds with τ_t replaced by ρ_t, the coarsest function of the frame with
x_t ⟂ W_t | ρ_t (the part of the frame shared with the rest of the video). Under
(a), ρ_t is a function of τ_t.

Prior work. For the ordinary information bottleneck with a fixed external target
the same averaging construction is published (Armstrong, arXiv 2604.26744). Here
the target is the representation of other frames under the same encoder.

### 3.3 What the representation holds (keeping)

Take the past to be the last step, C_t = (s_{t-1}, a_{t-1}), and write
ν_{t-1} = (τ_{t-1}, a_{t-1}),

    A(q) = I(s_t; C_t),      R(q) = I(s_t; x_t | C_t),      I_τ = I(τ_t; ν_{t-1}).

Theorem 3.3 (proved). Assume (S1) to (S4) and (a), and I_τ < ∞. Let q_λ maximise
A − λR. Then for every encoder q_0,

    I_{q_λ}(τ_t; ν_{t-1} | s_t)  ≤  I_τ − A(q_λ)  ≤  [ I_τ − A(q_0) ] + λ R(q_0).

In words: the left side is what the representation fails to capture of the
relation between its frame and the step before. It is at most how far any
reference encoder is from capturing everything, plus λ times what that reference
takes from the frame beyond the past. If the target representation takes finitely
many values, taking q_0 = T gives the bound λ H(τ_t | ν_{t-1}): with a block on a
grid, at most λ times the entropy of the block's move.

Proof. From (2.1) and (2.2): (F1) s_t ⟂ (ν_{t-1}, s_{t-1}) | τ_t, and
s_{t-1} ⟂ (τ_t, s_t) | ν_{t-1}. (F2) By F1 and data processing,
A(q) ≤ I(s_t; ν_{t-1}) ≤ I_τ. (F3) The chain rule for I(τ_t, s_t; ν_{t-1}), which
equals I_τ by F1, gives I(τ_t; ν_{t-1} | s_t) = I_τ − I(s_t; ν_{t-1}). The first
inequality is F3 with F2. For the second, q_λ is a maximiser and R ≥ 0, so
A(q_λ) ≥ A(q_λ) − λR(q_λ) ≥ A(q_0) − λR(q_0).

Consequences. For finitely many target values the bound is λ H(τ_t | ν_{t-1}). For
I_τ < ∞ in general there are quantisations q_0 of τ with A(q_0) within ε of I_τ and
R(q_0) finite, so the left side tends to 0 as λ → 0. For I_τ = ∞ (a continuous
value that persists exactly) the bound on precision given by the prior on the
first representation is needed; not written out. (The working record writes the
theorem for the context s_{t-1} alone; the argument is the same with the action.)

Lemma 3.4 (when keeping means all of the target; outlined). Suppose the step
before distinguishes beliefs about the current state:

    μ ↦ ∫ P(ν_{t-1} ∈ · | z_t = z) μ(dz)    is injective on laws μ over the state.            (3.5)

If I(τ_t; ν_{t-1} | s_t) = 0, then τ_t is a function of s_t.

Argument. P(ν_{t-1} ∈ · | τ_t) = ∫ P(ν_{t-1} ∈ · | z_t) P(dz_t | τ_t), because given
z_t the frame is independent of the past. Different values of τ_t are different
posteriors P(z_t | τ_t), and by (3.5) give different laws of ν_{t-1}. The premise
says P(ν_{t-1} | τ_t, s_t) = P(ν_{t-1} | s_t), so given s_t the target can take
only values with one and the same law of ν_{t-1}, that is, one value.

In words: (3.5) is a completeness condition of the kind Hu and Schennach assume.
It is the condition under which what a frame shares with the step before is
everything the frame says about the state.

Corollary 3.5 (the claim (1.2)). Under the assumptions of Theorems 3.2 and 3.3 and
(3.5), as β ↓ 1 the representation of a maximiser is a one-to-one function of the
target representation, up to randomness of the encoder's own: s_t = h(τ_t). If
frames determine the state, s_t = h(z_t).

### 3.4 The predictor answers "what if another action"

Lemma 3.6 (the belief about the true state does not depend on the collector;
proved). Under (S1) to (S3), for every t,

    P(z_t ∈ dz | x_1..x_t, a_1..a_{t-1}) = B_t(dz; τ_1..τ_t, a_1..a_{t-1}),
    B_t ∝ ∫ p(z_1) Π_{i≤t} ℓ(τ_i, z_i) Π_{i<t} P(dz_{i+1} | z_i, a_i),

and B_t is the same function for every collector of (S3).

Proof. The joint density is
p(z_1) Π_i k(x_i) ℓ(τ_i, z_i) Π_i π(a_i | x_1..x_i, a_1..a_{i-1}) Π_i P(z_{i+1} | z_i, a_i).
As a function of the states, k and π are constants and cancel in the conditional
law of the states. What remains involves the frames only through their targets.

In words: what frames and actions say about the true state passes through the
targets and the actions alone, by one formula, whatever the collector looked at. A
collector's reaction to the dot is its private coin. A pixel controller that pushes
left whenever the dot is in the left half tells an observer nothing about the
block beyond what the block's appearance shows.

Proposition 3.7 (validity under new actions; proved). Under (S1) to (S4):

(i) If τ_t is a function of s_t for every t, then

    p(s_{t+1} | s_1..s_t, a_1..a_t) = ∫ p(s_{t+1} | z_{t+1}) P(dz_{t+1} | z_t, a_t) B_t(dz_t; τ_1..τ_t, a_1..a_{t-1}),

the same for every collector, and equal to the law of the next representation
when a_t is set from outside.

(ii) More generally the same conclusion holds for any representation with

    a_t ⟂ (z_1..z_t) | (s_1..s_t, a_1..a_{t-1})        for every t,                           (3.6)

and (3.6) also holds when the representations hold everything the collector used,
a_t ⟂ (x_1..x_t) | (s_1..s_t, a_1..a_{t-1}).

Proof. (i) P(z_t | s_1..s_t, a_1..a_t) is the average of
P(z_t | x_1..x_t, a_1..a_t) over the frames given the representations; by Lemma 3.6
that quantity is a function of the targets and actions, which the representations
determine; a_t adds nothing because it is drawn from the frames and private
randomness. s_{t+1} depends on the rest only through z_{t+1}. (ii) (3.6) is
sequential ignorability given the representation history; the conclusion is the
g-formula.

In words: a predictor trained on representations that hold their targets tells
what a different action would do, although the actions in the data were chosen by
looking at the frames. If the representation drops part of the target that the
collector used, it does not: with two state bits, an encoder that keeps the first,
a collector that sets the action equal to the second, and a next state whose first
bit equals the second, the predictor says the action sets the bit, and under a new
policy the action has no effect.

Check. Exact enumeration (3 state values, a noisy 3-valued observation, a noise
bit, 2 actions, 4 frames; `.tmp/identifiability-20261205/feedback_checks.py`): the
largest change of the predicted law of the next observation, against random
actions, is below 3e-15 for four collectors of (S3); 1.3e-2 for a collector that
reads the true state; 6.5e-4 and 4.8e-3 for a representation that drops part of
the target.

### 3.5 The transition law of the true state

Under blur, s_t = h(τ_t) is still a noisy reading of z_t. The law of the true
state's motion is identified from three consecutive readings.

Proposition 3.8 (raw frames cannot serve as the three readings; classical in
substance). If a frame is not a one-to-one function of its target representation,
then for every bounded f with f(x) ≠ E[f(x) | τ], the function
g = f − E[f | τ] is non-zero and

    E[ g(x_t) | x_{t'} ] = 0      for every other frame x_{t'}   (under (a)).

In words: the theorem of Hu and Schennach assumes that one measurement is complete
for another: no non-zero function of it has conditional mean zero given the other.
"The dot's place minus its mean" is such a function. So the theorem cannot be
applied to frames of which a part is unrelated to the state, and can be applied to
one-to-one functions of their targets. With noise on every pixel the whole frame
can be its own target, and then nothing is excluded. The argument is the one
behind Bahadur's theorem (a boundedly complete sufficient statistic is minimal);
Hu and Shum (2012) reduce their observations by hand for the same reason.

Theorem 3.9 (the transition law; published decomposition, with the parts proved
here marked). Assume (S1), (S2), s_t = h(τ_t) with h one-to-one, and, for the law
of (s_{t-1}, s_t, s_{t+1}) under actions set from outside (in case (ii) below, for
the law given a_t = a, for each a):

    (A1)  bounded densities;
    (A2)  the operators μ ↦ ∫ p(s_{t+1} | z_t = z) μ(dz) and g ↦ E[ g(s_{t+1}) | s_{t-1} ] are injective;
    (A3)  for z ≠ z′:  p(s_t | z_t = z) ≠ p(s_t | z_t = z′);
    (A4)  z ↦ p(s_{t+1} = · | z_t = z) is a C¹ embedding of the state space into L¹,
          for the true model and for the fitted one.

Then the law of three consecutive representations for each value of the actions
determines

    p(s | z),      P(z_{t+1} | z_t, a_t),      p(z_t),      and the dimension n,

up to a C¹ diffeomorphism of the state space. The actions may come

    (i)   from outside; or from any collector of (S3) such that each of the two actions a_{t-1}, a_t
          had positive probability given the representations and actions before it;
    (ii)  from a collector that reads only the current frame or the current true state,
          a_t ~ π(· | x_t, z_t), such that every action has positive probability in every state.

In words: from the model's representations of blurred frames alone, the law of
where the block's true position goes after a push is determined, up to a smooth
relabelling of the state, together with the number of state variables.

Proof. Decomposition (published: Hu and Schennach 2008; for a vector state Li et
al., arXiv 2510.18310). For each value y of s_t,

    L_{y; s_{t+1} | s_{t-1}} L_{s_{t+1} | s_{t-1}}^{-1} = L_{s_{t+1} | z_t} D_{y | z_t} L_{s_{t+1} | z_t}^{-1},

with D the multiplication by p(s_t = y | z_t). The left side is a function of the
observed law; uniqueness of the spectral decomposition gives the set of functions
{ p(s_{t+1} | z_t = z) } without labels.

Smooth relabelling (proved here). Let F(z) = p(s_{t+1} = · | z_t = z) for one model
and F̂ for an observationally equivalent one; by (A4) both are C¹ embeddings with
the same image. Then h̃ = F̂⁻¹ ∘ F is a homeomorphism, so the two state spaces
have the same dimension (invariance of domain). For smoothness fix z_0 and
ẑ_0 = h̃(z_0); the range V of DF̂(ẑ_0) has dimension n, so there is a bounded
projection P of L¹ onto V; P ∘ F̂ has an invertible derivative at ẑ_0, hence a C¹
local inverse G; and near z_0, h̃(z) = G(P F(z)). The same with the roles exchanged
gives the inverse.

Transition. p(s_{t+1} | z_t = z, a) = ∫ p(s_{t+1} | z′) P(dz′ | z, a), and the
injectivity in (A2) determines P(· | z, a).

Case (i) (proved here). By Proposition 3.7 (i) each conditional on the left of

    E_h[ p(s_{t-1} | h) p(s_t | h, s_{t-1}, a) p(s_{t+1} | h, s_{t-1}, s_t, a, a′) ]
      = ∫ p_{t-1}(dz_{t-1}) p(s_{t-1} | z_{t-1}) P(dz_t | z_{t-1}, a) p(s_t | z_t) P(dz_{t+1} | z_t, a′) p(s_{t+1} | z_{t+1}),

with h the representations and actions before t − 1, is the model's predictive law;
the product averaged over h is the filter recursion. The left side is a function
of the observed law where the two actions have positive probability; the right
side is the law under actions set from outside.

Case (ii) (proved here, given the decomposition). The parents of z_{t+1} are
(z_t, a_t), and every path from s_{t-1} to s_t passes through z_t, so given
(z_t, a_t) the three representations are independent:

    p(s_{t-1}, s_t, s_{t+1} | a_t = a) = ∫ p(s_{t-1} | z_t) p(s_t | z_t, a) p(s_{t+1} | z_t, a) p(dz_t | a).

The decomposition within the stratum a_t = a gives the pairs
( p(s_{t+1} | z_t = z, a), p(s_{t-1} | z_t = z) ); the second member does not depend
on a and labels the states consistently across strata. (Enumeration: the
conditional mutual informations are below 2e-16 nats.)

Prior work for the feedback cases: a scalar true state with feedback limited to
one period, from four or five periods (Hu and Shum 2012); finite states, four
periods (Higgins and Jochmans 2025). The route of case (ii) was not found.

Corollaries. The belief B_t is identified up to the same relabelling. Results on
individual causal variables for noise-free temporal models are statements about a
transition law under a change of variables, so they apply to P(z_{t+1} | z_t, a_t)
after this step (structural priors such as sparse updates; deferred by the project
lead until the state-level result exists).

Estimator. Stage 1: the objective (3.1), no model of pixels. Stage 2: a
state-space model fitted to the sequence of representations and actions, where
densities exist in d dimensions. By Lemma 3.6,

    log p(x_1..x_T, a_1..a_T) = Σ_t log p(x_t | τ_t) + Σ_t log p(τ_t | τ_{<t}, a_{<t}) + Σ_t log π(a_t | x_{≤t}, a_{<t}),     (3.7)

three terms with separate parameters: the law of the frame-specific noise, a hidden
Markov model seen through the targets, and the collector. The world model is the
middle term, the same expression as for actions set from outside, so Stage 2 is
fitted the same way whatever the collector looked at.

### 3.6 The data-collection policy in general

Proposition 3.10 (a frame's noise cannot be forecast; proved). Under (S1) to (S3),
for every collector,

    x_t ⟂ (x_1..x_{t-1}, a_1..a_{t-1}) | τ_t.                                        (3.8)

Hence for every encoder I(s_t; past) ≤ I(τ_t; τ_1..τ_{t-1}, a_1..a_{t-1}), with
equality for s_t = τ_t.

Proof. Given z_t the frame is independent of everything earlier, by (S2), and
p(x_t | z_t, τ_t) = p(x_t | τ_t) by sufficiency:

    p(x_t, earlier | τ_t) = ∫ p(x_t | z_t, τ_t) p(earlier | z_t, τ_t) p(dz_t | τ_t) = p(x_t | τ_t) p(earlier | τ_t).

The inequality is data processing with Lemma 3.6.

In words: the only part of a frame that the past says anything about is its target
representation. The dot in frame t was drawn after the past was fixed, so nothing
earlier predicts it, whether or not the collector reacts to dots. As a thing to be
predicted, noise never earns anything. An incentive to hold noise can only come
from the representation's other role, as part of the past for the next step.

Proposition 3.11 (without (a) the removal can fail; exact example). The frame shows
state bits b_t (fresh and fair at each step) and c_t, and a noise bit u_t with
P(u_t = 1) = 0.2. The collector takes a_t = u_t. The next state has c_{t+1} = b_t if
a_t = 1, and a fresh fair bit otherwise. Two encoders: "state" stores (c_t, b_t);
"noise" stores (c_t, m_t) with m_t = b_t if u_t = 1 and a private random bit
otherwise. With a one-step past and λ = 0.1 (β = 1.1), in nats per frame:

                                         I(s_t; past)    I(s_t; x_t)    objective (3.4)
    collector a_t = u_t        state     0.1386          1.3863         +0.0139
                               noise     0.1386          0.8318         +0.0693
    actions independent        state     0.1386          1.3863         +0.0139
    of the frame               noise     0.0040          0.8318         −0.0787

The predictor learned with the "noise" encoder has p(c_{t+1} = m_t | m_t, a_t = 1) = 1.
Under a new policy that always takes action 1 it predicts the next state bit
correctly in 60 percent of frames; with the "state" encoder, in every frame.

In words: the collector's reaction to the noise bit tells when b will matter, so
storing b only then is cheaper. The representation then lacks part of its target,
(3.6) fails, and the predictor mistakes "the action reveals what was stored" for
"the action causes it". (Computation: `.tmp/identifiability-20261205/collector_reads_noise.py`.)

Proposition 3.12 (weights restore the guarantee; argued). For a predictor that
reads one step back, multiply the term of the objective for frame t by

    w_t = p_0(a_{t-1}) / π(a_{t-1} | x_1..x_{t-1}, a_1..a_{t-2}),

with p_0 a fixed law of actions that puts mass only where π(· | history) does.
Under the weighted law of (x_1..x_{t-1}, a_{t-1}, x_t) the action a_{t-1} is drawn
from p_0 independently of all frames before it, and the world then makes its
transition. Given τ_{t-1} the noise of frame t − 1 is then independent of
(a_{t-1}, x_t), and by (3.8) the noise of frame t is independent of
(x_{t-1}, a_{t-1}) given τ_t, so

    p_w(x_t, x_{t-1} | τ_t, τ_{t-1}, a_{t-1}) = p(x_t | τ_t) p(x_{t-1} | τ_{t-1}),

which is step (i) of the proof of Theorem 3.2. So Theorems 3.2 and 4.1 hold for the
weighted objective for every collector of (S3). A predictor that reads k steps
back needs the product of the k weights of the actions in its past.

In words: the collector read nothing but recorded frames, so the probability of
each recorded action can be estimated from the data and divided out. The weighted
data look as if actions had been chosen independently of the frames, and the
guarantee holds again. It needs a collector that varied its actions; a collector
that is a deterministic function of the frame cannot be corrected by any method,
because the action's effect cannot then be told from the effect of what it reacted
to. In the example the order of the two encoders reverses once actions are
independent of the noise bit (last two rows).

Decision of the project lead (7 December): the weights stay in the theory. One
synthetic test of Propositions 3.11 and 3.12 is nice to have and may be skipped if
it fails, because real-world experiments run in another session.

Prior work. The mechanism of Proposition 3.11 is published for models that do not
carry what the policy looked at (Rezende et al., arXiv 2002.02836; Ortega et al.,
arXiv 2110.10819; Suau, Spaan, Oliehoek, arXiv 2306.02419). Weights of this kind are
published for sequence prediction and for environment models (Lim, Alaa, van der
Schaar 2018; arXiv 2206.04890). Not found in 30 lookups: the statement for a
representation learned under an information trade-off, the weights inside such an
objective with its guarantee, and (3.8).

## 4. Part B: the variants and their data regimes

### 4.1 The four variants

All have the form

    J(q) = R(q) − β · inf_θ E KL( q(s_t | x_t) ‖ p_θ(s_t | past) ) + Φ,                      (4.1)

where Φ is any term that depends on the encoder only through the law of the
representations and actions (for example a KL of the representation's marginal to
a standard normal). They differ in the first term R.

    V1   contrastive          R = an estimate of I(x_t; s_t) from N samples, with the encoder's own
                              density as critic; it cannot exceed ln N
    V2   Gaussian closed form R = ½ log det( I + Cov(m)/σ² ), for an encoder N(m(x), σ² I);
                              equal to I(x_t; s_t) when the representations are Gaussian
    V3   decoder on the       R = sup_φ E log p_φ(x_t | ŝ_t),   ŝ_t ~ p_θ(· | past):
         forecast             a pixel decoder that must draw frame t from the predictor's forecast,
         (generative)         made before frame t
    V4   decoder on the       R = sup_φ E log p_φ(x_t | s_t):
         representation       a pixel decoder that draws frame t from its own representation
         (comparison)         (the reconstruction term of current generative world models)

V3 and V4 are the two generative approaches. They use the same decoder and differ
only in what the decoder is shown.

### 4.2 One statement for all variants

For an encoder q let q° be as in Theorem 3.2, and define

    κ_R = sup over q with I_q(s_t; x_t | τ_t) > 0 of   [ R(q) − R(q°) ] / I_q(s_t; x_t | τ_t).        (4.2)

In words: κ_R is the most that the first term can gain per nat of frame-specific
noise held in the representation.

Theorem 4.1 (proved). Assume (S1) to (S4) and (a), or the weights of
Proposition 3.12. For every encoder q and every family of predictors,

    J(q°) − J(q) = β I_q(s_t; x_t | τ_t) − [ R(q) − R(q°) ]  ≥  (β − κ_R) I_q(s_t; x_t | τ_t).

If β > κ_R, every maximiser satisfies I(s_t; x_t | τ_t) = 0.

Proof. By (3.2) the KL term is I(s_t; x_t | past) plus a term that depends only on
the law of representations and actions. That law, and Φ, are the same under q and
q° (Theorem 3.2 (i)). By (3.3) and Theorem 3.2 (i), (ii),
I(s_t; x_t | past) = I(s_t; x_t) − I(s_t; past) falls by exactly I_q(s_t; x_t | τ_t).

In words: the representation of a maximiser holds no frame-specific noise whenever
β is larger than what the variant's first term pays per nat of such noise. The
variants differ in that price, and in whether the price depends on the data:

    variant                        κ_R                                     noise excluded for
    exact I(x_t; s_t) (V1, V2)     1                                       β > 1
    V3, decoder on the forecast    0                                       every β > 0
    V4, decoder on the             depends on the data                     β above a value that depends
        representation             (Proposition 4.3)                       on the data

For V1 and V2 the value 1 is that of the exact term they estimate
(Theorem 3.2 (ii)); the effect of the estimates is in 4.5. For V3 see
Proposition 4.4.

### 4.3 The decoder on the representation: its threshold is a property of the data

Proposition 4.2 (published identity). For a decoder family 𝒟,

    sup_{φ∈𝒟} E log p_φ(x_t | s_t) = I(x_t; s_t) − h(x_t) − G_𝒟(q),
    G_𝒟(q) = inf_{φ∈𝒟} E KL( p_q(x_t | s_t) ‖ p_φ(x_t | s_t) ) ≥ 0.

In words: the reconstruction term is the mutual information, minus a constant,
minus the misfit of the best decoder of the family to the true law of the frame
given the representation. If the family contains that law for every encoder,
G = 0, V4 has the same maximisers as the exact objective, and κ = 1. This is the
sense in which the two families "implement the same principle". (Barber and
Agakov; Poole et al., arXiv 1905.06922; Alemi et al., arXiv 1711.00464; in the
sequential setting Dreamer, arXiv 1912.01603, Appendix B.) In general

    κ_𝒟 = 1 + sup_q [ G_𝒟(q°) − G_𝒟(q) ] / I_q(s_t; x_t | τ_t):

taking noise out of the representation saves β nats per nat of noise and costs
the increase of the decoder's misfit.

Proposition 4.3 (general form of the threshold; proved for a squared-error
decoder). Let 𝒟 be the Gaussian decoders with a fixed pixel variance σ_x² and any
mean function. Then

    sup_φ E log p_φ(x_t | s_t) = − E‖ x_t − E[x_t | s_t] ‖² / (2σ_x²) + const,

    κ_𝒟 = (1 / 2σ_x²) · sup_q  [ E‖x_t − E[x_t | s°_t]‖² − E‖x_t − E[x_t | s_t]‖² ] / I_q(s_t; x_t | τ_t).        (4.3)

Suppose in addition that the frame-specific noise is an image n_t that is
independent of the state content and is added to it or drawn in pixels of its own,
x_t = g(τ_t) + n_t. Let

    D_n(r) = min over codes c with I(c; n_t) ≤ r of E‖ n_t − E[n_t | c] ‖²

be the distortion-rate function of the noise image. Then:

    (i)   if β < −D_n′(0) / (2σ_x²), every maximiser of V4 holds frame-specific noise;
    (ii)  if the noise is drawn in pixels of its own and β > −D_n′(0) / (2σ_x²), no maximiser does.

In words: −D_n′(0) is the squared pixel error that the first nat about the noise
saves. V4 excludes the noise exactly when β exceeds that saving divided by twice
the decoder's pixel variance. This threshold is a property of the data: it grows
with the size and the contrast of the noise. For V1 and V2 the threshold is 1 and
for V3 it is 0, for every data set.

Examples.

- A dot of n pixels and contrast Δ at one of K places: a code with posterior p over
  places leaves error nΔ²(1 − Σ_k p_k²) and carries ln K − H(p) nats, so
  −D_n′(0) = nΔ² ρ_K with ρ_K = max_p (Σ_k p_k² − 1/K)/(ln K − H(p)) ≥ (1 − 1/K)/ln K.
  For K = 1000, ρ_K = 0.1446, equal to (1 − 1/K)/ln K to four decimals; for K = 10 it
  is 0.405 against 0.391 (`.tmp/identifiability-20261205/decoder_threshold.py`). The
  threshold is β > nΔ² ρ_K / (2σ_x²): it grows in proportion to the dot's size.
- A region flickering at random between two images at distance ‖d‖:
  −D_n′(0) = ‖d‖²/2, threshold β > ‖d‖² / (4σ_x²), growing with the region's area.
- Gaussian pixel noise with covariance Σ_n, independent of the state:
  −D_n′(0) = 2 λ_max(Σ_n), threshold β > λ_max(Σ_n) / σ_x².

Proof. The first display: for a Gaussian with fixed variance the best mean is the
conditional mean. (4.3) is (4.2). For the rest, s°_t is independent of n_t, so
E‖x − E[x | s°]‖² = E‖g − E[g | s°]‖² + E‖n − E n‖², and the law of (τ_t, s°_t) is
that of (τ_t, s_t), so the first terms agree under q and q°. (i) Let q* be an
encoder that holds no noise, and add to its representation a code c of the noise
that is independent of everything else and carries r nats. The squared error falls
by D_n(0) − D_n(r) (c is independent of the state content, so the cross term
vanishes) and the KL term rises by βr (c is not predicted by the past, by (3.8)).
D_n is convex, so (D_n(0) − D_n(r))/r → −D_n′(0) as r → 0, and for β below the
threshold a small r raises the objective. So no encoder without noise is a
maximiser. (ii) With pixels of its own the cross term vanishes for every encoder,
the numerator of (4.3) is at most D_n(0) − D_n(I(s_t; n_t)), and
I(s_t; n_t) ≤ I(s_t; x_t | τ_t); by convexity the ratio is at most −D_n′(0). Apply
Theorem 4.1.

The window. The same β also prices the state. In the simplified world of 4.5, V4
keeps a state component c only if β < V_c / (2σ_x² H_c^inn). So V4 holds exactly the
state only for

    max over noise of ( −D_n′(0) ) / (2σ_x²)  <  β  <  min over state components of V_c / (2σ_x² H_c^inn),

a window whose two ends depend on the data and which is empty when some noise
source saves more pixel error per nat than some state variable has pixel variance
per unpredicted nat.

### 4.4 The decoder on the forecast: the threshold is zero

Proposition 4.4 (proved). For every decoder family and every family of predictors,
under the assumptions of Theorem 4.1, the first term of V3 satisfies
R(q°) = R(q), so κ = 0 and

    J(q°) = J(q) + β I_q(s_t; x_t | τ_t)        for every β > 0.

Proof. By (2.2) at time t − 1, x_{t-1} ⟂ (a_{t-1}, x_t) | τ_{t-1}, so the law of
(s_{t-1}, a_{t-1}, x_t) is the same under q and q°; by Theorem 3.2 (i) so is the
predictor's optimum, hence the law of (ŝ_t, x_t), and the best value of
E log p_φ(x_t | ŝ_t) over any family is a function of that law only. The same holds
for a decoder that is given the predictor's parameters or the past itself.

In words: a decoder that has to draw frame t from a forecast made before frame t
can never be helped by noise specific to frame t, because no forecast knows where
the dot will land. So the single change from V4 to V3, showing the decoder the
forecast in place of the frame's own representation, replaces a threshold that
depends on the data by zero. (For frames that determine the state this statement
was derived in the method-design session; not found in print as a theorem.)

### 4.5 What each variant keeps (simplified world)

Simplified world: a frame is a tuple of independent components drawn in separate
regions, each a one-to-one image of a discrete stationary Markov chain c_t; noise
components are independent over time. For a component: entropy H_c; unpredicted
part H_c^inn = H(c_t | c_{t-1}); pixel variance V_c; V_c^res, the pixel variance
left given what the decoder of V3 is shown. Noise has H_c^inn = H_c and
V_c^res = V_c. Encoders keep or drop each component whole.

Proposition 4.5 (calculation). The value of keeping component c, and the rule:

    exact I(x_t; s_t)    H_c − β H_c^inn                          keep ⟺ (H_c − H_c^inn)/H_c > λ/(1+λ)
    V3                   (V_c − V_c^res)/(2σ_x²) − β H_c^inn      keep ⟺ (V_c − V_c^res)/(2σ_x²) > β H_c^inn
    V4                   V_c/(2σ_x²) − β H_c^inn                  keep ⟺ V_c/(2σ_x²) > β H_c^inn

In words: without a decoder a component is kept by its predictable share, whatever
its size in pixels. A decoder on the forecast keeps a component by the pixel
variance the forecast explains per unpredicted nat; it never keeps noise and always
keeps content that moves deterministically. A decoder on the representation keeps
a component by its pixel variance per unpredicted nat, noise included.

Notes. (1) If the decoder of V3 is shown a sample of the forecast, the residual is
taken given the sample; for a two-pattern component that stays with probability
0.9 and has pixel variance 0.25 it is 0.148, against 0.090 given the predictor's
parameters. (2) Partial codes of a component are not considered here;
Proposition 4.3 is the version of the V4 rule for noise that allows them.

The estimates in V1 and V2 (readings, with a small computation).

- V1. Model the cap as R = min(I(x_t; s_t), ln N). Below the cap the rule is that of
  the exact term. At the cap no further component with H_c^inn > 0 is kept, however
  predictable. For N = 1024 the cap is 6.93 nats.
- V2. Exact when the representations are jointly Gaussian with a Gaussian
  predictor. Otherwise a number of the representation is kept by the correlation r
  of its consecutive values: with u = Var(m)/σ² it is kept if
  (β/2) ln(1 + u − r²u²/(1 + u)) − ½ ln(1 + u) + σ²u/2 < 0 for some u. For one binary
  component with flip probability p and σ = 0.1 at β = 1.1: the exact rule keeps it
  for p < 0.324, this form for p < 0.250
  (`.tmp/identifiability-20261205/arm_thresholds.py`).

### 4.6 The data regime in which each variant is favoured

Proposition 4.6 (calculation, simplified world). Call a variant right on a world if
some setting of β (and σ_x) makes it keep every state component and no noise
component.

    exact I(x_t; s_t):   right for      1 < β < min over state of H_c / H_c^inn                  (never empty)
    V3:                  right for      0 < β < min over state of (V_c − V_c^res)/(2σ_x² H_c^inn)   (never empty)
    V4:                  right for      max over noise of (−D_n′(0))/(2σ_x²) < β < min over state of V_c/(2σ_x² H_c^inn)
                                        (empty for many worlds)

Hence every world on which V4 is right is a world on which V3 is right, and not
conversely.

In words: for the decoder-free objective and for the decoder on the forecast, the
lower end of the admissible range of β is a constant of the method (1 and 0), and
some β is right on every world. For the decoder on the representation both ends
depend on the data, and the range closes as soon as some noise source is worth
more pixels per nat than some state variable.

The regimes.

    data regime                                                  favoured           why
    frames with little noise (every noise source saves less      all four are       V4's window is open; this is the
    pixel error per nat than any state variable has per          right              only regime in which V4 is right
    unpredicted nat)
    heavy frame-specific noise; state large in pixels and        V3                 threshold 0 whatever the noise; no
    predictable; or a frame generator is wanted                                     estimate of information; V4 is wrong
    heavy noise; state small in pixels or strongly random;       V1                 its rule ignores pixels; no shape is
    content discrete or multi-modal, below ln N nats                                assumed; V3 needs a very small β
    heavy noise; state small in pixels; content continuous       V2                 no cap; exact for Gaussian content;
    and of large entropy                                                            V1 is capped at ln N

What this says about current models. Reconstruction-based world models are V4. The
regime in which V4 is right, frames with little noise relative to the state, is
that of clean simulators and is not the regime of real video, where lighting,
texture and background unrelated to the state carry most of the pixel variance.
There, by Proposition 4.3, no fixed β excludes the noise without also dropping
state. The decoder on the forecast (V3) and the decoder-free variants (V1, V2)
have thresholds that do not depend on the data. Between the two generative
approaches the difference is one change, what the decoder is shown.

Standing of 4.6: the ranges are exact in the simplified world for encoders that
keep or drop whole components, with Proposition 4.3 for the lower end of V4. The
assignment of V1 and V2 to regimes rests on the readings of 4.5. The sentence on
real video is a prediction, not a result.

### 4.7 Two further statements

Proposition 4.7 (one model, two estimators; proved). For actions set from outside,
(3.7) reads

    log p(x_1..x_T | a_1..a_T) = Σ_t log p(x_t | τ_t) + log p(τ_1..τ_T | a_1..a_T).

In words: a generative world model fits both terms through its decoder, so it must
also learn the law of the noise (where dots are drawn). The decoder-free route
fits only the second term, in the space of representations. Both estimate the same
hidden Markov model; identification is the same question for both. Identifiability
results for generative models under observation noise assume the noise's form,
most often additive and Gaussian, because that route has to write down p(x | z);
the decoder-free route uses only that the noise is specific to its frame.

Proposition 4.8 (the encoder the variants use; proved for added noise). For
encoders N(m(x), σ² I) with σ fixed, h(s_t | x_t) is a constant and the exact
objective is

    J(q) = h(s_t) − β h(s_t | past) + const = I(s_t; past) − λ h(s_t | past) + const.

It depends only on the law of the representations, and q° of Theorem 3.2 is not in
the class, so the proofs of Theorems 3.2 and 4.1 do not carry over. Proved in this
class: if m(x) = m_1(τ) + g(u) with g_t = g(u_t) independent of everything else,
then

    J(m_1) − J(m) ≥ λ I(s_t; g_t | past) ≥ λ I(s_t; g_t).

Proof. Write s′ = m_1(τ) + σε and s = s′ + g. Each s depends on the rest only
through its s′, so I(s_t; past) ≤ I(s′_t; past′). And
h(s_t | past) = h(s′_t | past) + I(s_t; g_t | past) ≥ h(s′_t | past′) + I(s_t; g_t | past),
because g_t is independent of (s′_t, past) and the past is past′ plus independent
noise.

In words: if the encoder adds a function of the dot's place to its mean, in spare
numbers or on top of the block's code, dropping that function raises the objective
by at least λ times the information the representation held about the dot. Open
in this class: noise that enters the mean in another way, and noise whose law
depends on the state.

## 5. Part C: what the experiments would have to show

Run by the method-design session; nothing has run. For Part A: every variant
excludes the dot and keeps the 5 numbers, on sharp frames with a dot. For Part B,
one scenario per prediction of Section 4:

    scenario                                                predicted
    state content above ln N nats                           V2, V3 hold; V1 loses content
    a binary component flipping with probability 0.30       V1 keeps it; V2 drops it (β = 1.1)
    a state variable small in pixels and partly random      V1, V2 keep it; V3 drops it at the same β
    a large flickering region unrelated to the state        V1, V2, V3 exclude it; V4 keeps it
    the dot's size and number of places varied              V4 starts to hold the dot at β = nΔ² ρ_K/(2σ_x²);
                                                            V1 to V3 exclude it at every size
    a collector that follows the dot in most steps          without weights the dot is stored and new actions
                                                            are mispredicted; with the weights, neither

Synthetic tests are nice to have and may be skipped if they fail; the real-world
experiments carry the evidence (project lead, 7 December).

## 6. Standing and nearest published work

    statement                         standing                         nearest published
    Identity 3.1                      proved                           predictive bottleneck reading: arXiv 2605.13013
    Theorem 3.2 (removal)             proved, unrestricted encoder     fixed external target: Armstrong, arXiv 2604.26744
                                      noise, collector (a)
    Theorem 3.3 (keeping bound)       proved, one step back            not found; limit case: Still, Crutchfield, Ellison,
                                                                       arXiv 0708.1580; Shamir, Sabato, Tishby 2010
    Lemma 3.4, Corollary 3.5          outlined                         Gaussian linear case: arXiv 2609.34375
    Lemma 3.6, Proposition 3.7        proved; enumeration              classical pieces (belief state, factorisation,
                                                                       sequential ignorability, g-formula)
    Proposition 3.8                   proved                           classical: Bahadur; remarks in Hu and Shum 2012 and
                                                                       arXiv 2510.18310, Appendix B
    Theorem 3.9                       decomposition published;         Hu and Schennach 2008; arXiv 2510.18310 (vector, no
                                      relabelling, dimension and       actions); Hu and Shum 2012 (scalar, feedback);
                                      cases (i), (ii) proved here      Higgins and Jochmans 2025 (finite)
    Proposition 3.10                  proved                           not found (30 lookups)
    Proposition 3.11                  exact example                    mechanism: arXiv 2002.02836, 2110.10819, 2306.02419
    Proposition 3.12                  argued                           weights for sequence prediction: Lim et al. 2018;
                                                                       arXiv 2206.04890
    Theorem 4.1                       proved, unrestricted encoder     not searched as a family statement
                                      noise
    Proposition 4.2                   published                        Poole et al. 2019; Alemi et al. 2018; Dreamer App. B
    Proposition 4.3                   proved (squared-error decoder,   linear models without time: Van Assel et al., arXiv
                                      independent noise)               2505.12477; Balestriero and LeCun, arXiv 2402.11337;
                                                                       not searched in this form
    Proposition 4.4                   proved                           not found as a theorem (nearest: arXiv 2106.07156)
    Propositions 4.5, 4.6             calculation, simplified world;   direction of 4.5 for linear models: Van Assel et al.
                                      V1, V2 lines are readings
    Proposition 4.7                   proved                           not searched
    Proposition 4.8                   proved for added noise           not searched

Searches: four background agents (about 41, 45, 60 and 30 lookups) on 6 December;
abstracts of the closest papers of the first three were fetched again by the main
session; equation and section numbers inside papers are as the agents reported
them. Literature notes E, H (theory framework), I and J in `frontier/records/literature/`.

## 7. Open points

1. Theorems 3.2 and 4.1 for the fixed-variance encoder beyond added noise
   (Proposition 4.8).
2. Lemma 3.4 and Corollary 3.5 in full; Theorem 3.3 for a past of many steps and
   for content of infinite predictive information.
3. Proposition 4.3 for noise that overlaps the state's pixels and depends on the
   state; the upper end of V4's window outside the simplified world.
4. Propositions 4.5 and 4.6 outside the simplified world and with partial codes;
   the cap of V1 and the rule of V2 as theorems.
5. Proposition 3.12 for predictors that read many steps back; a collector that saw
   more than the camera recorded, beyond Theorem 3.9 (ii).
6. Theorem 3.9 when the representation is only approximately a function of the
   target.
7. A second reader for every proof; a search for Propositions 4.3, 4.6, 4.7 and
   Theorem 4.1 as stated; the full texts not opened (Hu and Schennach 2008, the
   journal text of Hu and Shum 2012, Dreamer's Appendix B, Van Assel et al.).

## 8. Decisions of the project lead

- 5 December. The representation should hold everything in the present that bears
  on the future, including content that is fixed within a recording; a JEPA is read
  as an estimator, without a generative model, of the state as a whole. Individual
  causal variables need structural priors and come after.
- 6 December. Standard terms with formulas; every statement as a formula and in
  words. The theory is built on the general case (a frame is a noisy observation
  and need not determine the state). β is a constant above its threshold in the
  theory and a hyperparameter in experiments.
- 6 December (method-design session). Three variants run in parallel as
  implementations of one objective (V1, V2, V3); V4 is a comparison; the generative
  variant's theory follows one statement for the whole family (Theorem 4.1);
  sparsity is deferred.
- 6 December (late). Terms fixed as in Section 1. The paper's order is Parts A, B,
  C. The data-collection policy is to be treated in the general case.
- 7 December. The weights of Proposition 3.12 stay in the theory, with one optional
  synthetic test. The data regimes of the four variants are to be delineated
  (Section 4.6), and the dependence of V4's threshold on the data stated in general
  form (Proposition 4.3).

## 9. Corrections made during the session

- A target defined by what actions can change was withdrawn: content that is
  predictable is state (5 December).
- "The next step is the linear Gaussian case" was withdrawn: Theorem 3.2 is general.
- Completeness of one frame for another was first said to pass between frames and
  their targets; it does not (Proposition 3.8).
- Proposition 3.8 was first reported as not found and as the strongest statement;
  it is classical in substance and has content only when part of the frame is
  unrelated to the state.
- "A collector that looked at the frames leaves the guarantees intact" was too
  strong; see Propositions 3.11 and 3.12.
- The rule for V4 was first given for whole components only (threshold V_c/(2σ_x² H_c));
  with partial codes the threshold is −D_n′(0)/(2σ_x²), which is at least that and
  equal to it for a dot at many places (Proposition 4.3).
- Terms: "latent" for the representation, "statistic" for the target representation,
  "the policy" for the data-collection policy, and "memory" were replaced
  (6 December).

## 10. Numbering in the working record

    here                    working record (2026-12-06 framework note)
    Lemma 2.1               Lemma 1
    Identity 3.1            Section 1, (2) and (3)
    Theorem 3.2             Theorem 1
    Theorem 3.3             Theorem 2
    Lemma 3.4               Lemma 3
    Corollary 3.5           Corollaries 1 and 2
    Lemma 3.6               Lemma 6 (Section 9.2)
    Proposition 3.7         Sections 9.2 and 13.3
    Proposition 3.8         Lemma 2 (b), Proposition 6
    Theorem 3.9             Theorem 3, Lemma 5, Theorems 3a and 3b
    (3.7)                   Section 9.3 (b), Proposition 8
    Proposition 3.10        Section 13.1 (G1)
    Proposition 3.11        Section 13.2
    Proposition 3.12        Section 13.4
    Theorem 4.1             Theorem 4 (Section 12.1)
    Proposition 4.2         Proposition 7, Corollary 7b
    Proposition 4.3         new on 7 December
    Proposition 4.4         Proposition 10
    Proposition 4.5         Proposition 9, Section 12.4 c, Section 12.2
    Proposition 4.6         new on 7 December
    Proposition 4.7         Proposition 8
    Proposition 4.8         Proposition 11 (Section 12.3)
