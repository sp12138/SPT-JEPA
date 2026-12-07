# Theory framework: what a JEPA identifies under arbitrary observation noise (2026-12-06, second note)

Status: the framework adopted on 6 December as the basis of the paper's theory.
Theorems 1 and 2 and Lemmas 1, 2 and 5 are proved here by short arguments, with no
second reader; Lemma 3 is outlined; Theorem 3 invokes Hu and Schennach (2008).
Sections 9 to 12 were added later the same day: policies that choose actions by
looking at the frames (Section 9), decoder-based against decoder-free world models
(Section 10), the search of prior work for both and for Proposition 6
(Section 11), and one removal theorem for the whole family of objectives with
notes for the three empirical arms (Section 12). What is published and what was not found is in Sections 7 and 11.
Each statement is given as formulas and in words.

Terms (fixed on 6 December, late, at the project lead's request). In this note
"latent" means the representation s_t, the model's output for frame x_t; z_t is the
true state, the ground truth; τ_t, called "the statistic" below, is the target
representation, a function of the frame fixed by the world and never computed by
anyone; "the policy" is the data-collection policy. Section 13 and the overview
`2026-12-06-theory-overview-terms-objective-identification-variants.md` use these
terms; the overview is the place to start.

It replaces the framing of the two earlier notes in one respect: the assumption
that a frame determines the state is no longer the starting point. It becomes a
corollary case. The general case is the one of Hu and Schennach: a frame is a
noisy measurement of the state.

Notation follows `2026-12-06-training-objective-standard-notation-theory-and-implementations.md`.

## 1. Setting

Frames x_t, actions a_t. Encoder: a Markov kernel q(s | x) applied to each frame
with randomness of its own, so that

    s_t ⟂ W_t | x_t,                                                    (1)

where W_t is everything other than x_t and s_t (all other frames, actions and
latents). In words: once the frame is given, its latent is independent of the rest
of the video. This is a property of the encoder. It does not say that frames or
latents form a Markov chain, and s_t and s_{t-1} are dependent, through the states.

In the hidden Markov model below the graph is

    z_{t-1} → z_t → z_{t+1},     z_t → x_t → s_t,

and the only path from s_{t-1} to s_t is s_{t-1} ← x_{t-1} ← z_{t-1} → z_t → x_t → s_t,
which conditioning on x_t blocks. So (1) is consistent with Markov dynamics that
live among the z's only.

Objective, exact form, with a context C_t ⊂ W_t given to the predictor
(C_t = (s_{t-1}, a_{t-1}), or the whole past (s_{<t}, a_{<t})):

    J_λ(q) = I(s_t; C_t) − λ I(s_t; x_t | C_t),      λ > 0.

By (1), I(s_t; C_t | x_t) = 0, so the chain rule applied to I(s_t; x_t, C_t) gives

    I(s_t; x_t) = I(s_t; C_t) + I(s_t; x_t | C_t),                       (2)
    J_λ(q) = (1 + λ) I(s_t; C_t) − λ I(s_t; x_t).                        (3)

With β = 1 + λ this is I(x_t; s_t) − β E KL(q(s_t | x_t) ‖ p(s_t | C_t)) for the
true conditional p(s_t | C_t).

## 2. What the objective removes (Theorem 1; no model assumed)

Definition. ρ_t = R(x_t) is the minimal statistic of a frame with

    x_t ⟂ W_t | ρ_t.                                                    (4)

In words: ρ is the part of a frame that it shares with the rest of the video;
given ρ, the remainder of the frame is independent of everything else. Example:
for a frame showing a pushed block and a dot redrawn at random, ρ contains the
block as it appears in the frame and nothing of the dot.

Theorem 1. For an encoder q let K(s | ρ) = ∫ q(s | x) P(dx | R(x) = ρ) and
q°(s | x) = K(s | R(x)). Then

    (a)  Law_{q°}(s_t, C_t) = Law_q(s_t, C_t),
    (b)  I_{q°}(s_t; x_t) = I_q(s_t; ρ_t) = I_q(s_t; x_t) − I_q(s_t; x_t | ρ_t),
    (c)  J_λ(q°) = J_λ(q) + λ I_q(s_t; x_t | ρ_t).

Hence every maximiser of J_λ, for every λ > 0, satisfies I(s_t; x_t | ρ_t) = 0.

In words: take any encoder. Build a second one that looks only at the shared part
of the frame and then imitates the first encoder on a random frame with that
shared part. The rest of the video cannot tell the two encoders apart, so the
predictive term is the same. The second encoder takes nothing from the frame
beyond the shared part, so the compression term is smaller by exactly what the
first encoder took from the remainder. The latent of a maximiser therefore
contains no observation noise that is specific to its frame.

Proof. (a) From (4) at times t and t−1, with ρ_{t-1} a function of x_{t-1}:

    p(x_t, x_{t-1} | ρ_t, ρ_{t-1}, a_{t-1}) = p(x_t | ρ_t) p(x_{t-1} | ρ_{t-1}).

With (1), under q,

    p(s_t, s_{t-1} | ρ_t, ρ_{t-1}, a_{t-1})
      = ∫∫ q(s_t | x_t) q(s_{t-1} | x_{t-1}) p(x_t | ρ_t) p(x_{t-1} | ρ_{t-1}) dx_t dx_{t-1}
      = K(s_t | ρ_t) K(s_{t-1} | ρ_{t-1}).

Under q° the same product holds by construction, and the law of
(ρ_t, ρ_{t-1}, a_{t-1}) does not depend on the encoder. The same argument covers
any finite context. (b) ρ_t is a function of x_t, so
I(s_t; x_t) = I(s_t; ρ_t) + I(s_t; x_t | ρ_t); under q° the last term is 0 and the
channel from ρ_t to s_t is the same K. (c) Insert (a) and (b) into (3).

Scope. The encoder class must contain q° with q; the class of all stochastic
encoders does. An encoder restricted to a Gaussian posterior of fixed variance
does not in general.

## 3. What the objective keeps (Theorem 2; proved for a one-step context)

Take C_t = s_{t-1} and write

    A(q) = I(s_t; s_{t-1}),    R(q) = I(s_t; x_t | s_{t-1}),    J_λ(q) = A(q) − λ R(q),
    I_ρ = I(ρ_t; ρ_{t-1}).

Three facts follow from (1) and (4):

    (F1)  s_t ⟂ (ρ_{t-1}, s_{t-1}) | ρ_t     and     s_{t-1} ⟂ (ρ_t, s_t) | ρ_{t-1};
    (F2)  A(q) ≤ I(s_t; ρ_{t-1}) ≤ I_ρ                       (data processing, by F1);
    (F3)  I(ρ_t; ρ_{t-1} | s_t) = I_ρ − I(s_t; ρ_{t-1})      (if I_ρ < ∞).

F3 is the chain rule for I(ρ_t, s_t; ρ_{t-1}), which equals I_ρ because s_t adds
nothing about ρ_{t-1} once ρ_t is given.

Theorem 2. Let q_λ maximise J_λ. Then for every encoder q_0,

    I_{q_λ}(ρ_t; ρ_{t-1} | s_t)  ≤  I_ρ − A(q_λ)  ≤  [ I_ρ − A(q_0) ] + λ R(q_0).

Proof. The first inequality is F3 with F2. For the second, q_λ is a maximiser and
R ≥ 0, so

    A(q_λ) ≥ A(q_λ) − λ R(q_λ) ≥ A(q_0) − λ R(q_0).

In words: the left side is what the latent fails to capture of the relation
between its frame and the neighbouring frame. It is bounded by how far any
reference encoder is from capturing everything, plus λ times what that reference
encoder takes from the frame beyond its context.

Consequences.

(i) Discrete ρ with H(ρ_t | ρ_{t-1}) < ∞. Take q_0 = R, the statistic itself:
A(q_0) = I_ρ and R(q_0) = H(ρ_t | ρ_{t-1}), so

    I_{q_λ}(ρ_t; ρ_{t-1} | s_t) ≤ λ H(ρ_t | ρ_{t-1}).

(ii) I_ρ < ∞ in general. Mutual information is the supremum over finite
partitions, so there are quantisations q_0 of ρ with A(q_0) within ε of I_ρ and
R(q_0) ≤ H(q_0) < ∞. Hence the left side tends to 0 as λ → 0.

(iii) I_ρ = ∞, for example content with a continuous value that persists exactly.
Then J_λ has no maximiser unless precision is bounded, which is the role of the KL
to the initial prior; the statement then holds with I_ρ replaced by the supremum
of A under that bound. Not written out.

From sufficiency to a one-to-one map. I(ρ_t; ρ_{t-1} | s_t) = 0 means
P(ρ_{t-1} ∈ · | ρ_t, s_t) = P(ρ_{t-1} ∈ · | s_t): the latent is sufficient for ρ_t
with respect to the neighbouring frame. If different values r of ρ_t give
different laws P(ρ_{t-1} ∈ · | ρ_t = r), the posterior of ρ_t given s_t must sit on
one value, so ρ_t is a function of s_t. With Theorem 1 (s_t depends on x_t only
through ρ_t) the latent is ρ_t up to a one-to-one map and randomness of its own.

In words: as the KL coefficient falls to 1, the latent keeps everything the frame
shares with its neighbour, with an explicit bound on what is missed for each λ.
At λ = 0 the remainder of the frame is neither rewarded nor penalised, so
Theorem 1 gives nothing there and the pair of statements is a limit.

Left: the same bound for a context of the whole past (the sum over frames of
I(s_t; s_{<t}) is the total correlation of the latents, and the argument repeats
term by term); case (iii).

## 4. The hidden Markov model, and where Hu and Schennach's condition enters

Model. z_t is a controlled Markov process with values in a subset of R^n,

    z_{t+1} ~ P(· | z_t, a_t),     x_t ~ P(· | z_t),     x_t ⟂ (everything else) | z_t,

and the behaviour policy reads frames only through the statistic τ below (or
actions are exogenous). The emission P(x | z) is arbitrary: no additivity, no
Gaussianity, and a frame need not determine the state.

Definition. τ_t = T(x_t) is the minimal sufficient statistic of the frame for the
state: P(x_t ∈ · | z_t, τ_t) = P(x_t ∈ · | τ_t). In words: everything the frame
says about the state. With motion blur on the block and a random dot, τ is the
blurred block; the dot is gone, the blur stays.

Lemma 1 (the remainder is pure noise). x_t ⟂ W_t | τ_t.

    p(x_t, w | τ_t) = ∫ p(x_t | z_t, τ_t) p(w | z_t, τ_t) p(z_t | τ_t) dz_t = p(x_t | τ_t) p(w | τ_t).

The first factor is p(x_t | τ_t) by sufficiency; the second does not involve x_t
beyond τ_t because the rest of the process depends on the frame only through the
state and, for the actions, through τ_t. So τ satisfies (4) and ρ is a function of τ.

Lemma 2 (what passes between frames and their statistic; proved; corrected on
6 December after the search of prior work). Write

    (L_{x|z} μ)(·) = ∫ P(x ∈ · | z) μ(dz)                 (acts on measures over the state),
    (M_{x'|x} g)(x') = E[ g(x) | x' ]                       (acts on functions of a frame x).

(a) L_{x|z} is injective if and only if L_{τ|z} is, and P(x | z) ≠ P(x | z′) if and
only if P(τ | z) ≠ P(τ | z′):

    P(x ∈ A | z) = ∫ P(x ∈ A | τ) P(dτ | z),      P(τ ∈ B | z) = P(x ∈ T^{-1}(B) | z).

(b) If a frame is not a one-to-one function of its statistic τ, then M_{x'|x} is
not injective for any other frame x′: for a bounded f with f(x) ≠ E[f(x) | τ] on
a set of positive probability, g(x) = f(x) − E[f(x) | τ] is not zero and

    E[ g(x_t) | x_{t'} ] = E[ E[ g(x_t) | τ_t, x_{t'} ] | x_{t'} ] = E[ E[ g(x_t) | τ_t ] | x_{t'} ] = 0,

by Lemma 1.

In words: (a) the condition of Hu and Schennach that acts on the state (different
laws over the state give different laws of the measurement) is the same for frames
and for their statistic. (b) Their other condition, completeness of one measurement
for another (no non-zero function of the measurement has conditional mean zero
given the other), fails for raw frames as soon as a frame carries any noise of its
own. The function "the dot's position minus its mean" is such a function. It can
hold only for a measurement that is a one-to-one function of τ, and then only if τ
has no component whose mean given the state is constant.

Proposition 6 (the reduction is necessary). In the model above, if frames carry
frame-specific noise, the three-measurement theorem of Hu and Schennach does not
apply to (x_{t-1}, x_t, x_{t+1}): its assumption that M_{x_{t-1} | x_{t+1}} is
injective fails by Lemma 2 (b). It can apply to (s_{t-1}, s_t, s_{t+1}) when each
s_t is a one-to-one function of τ_t. So the passage from frames to their minimal
sufficient statistic, which Theorems 1 and 2 show the decoder-free objective
performs, is what makes the identification of the latent model possible for
high-dimensional observations, not a convenience.

The published applications of the theorem to vectors are consistent with this: in
arXiv 2510.18310 the windows of observations are chosen to have exactly the
dimension of the latent.

Scope of "frame-specific noise" (made precise after the search of Section 11). The
proposition bites when a frame is not a one-to-one function of τ, that is, when
some part of the frame has a law, given τ, that does not depend on the state: the
dot, a flickering region. It does not bite for noise that leaves no such part.
With dense additive noise, x = g(z) + ε, the minimal sufficient statistic can be
the whole frame (for Gaussian ε it is the projection of the frame onto the linear
span of { g(z) − g(z_0) }), and then there is nothing to remove. The argument is
the classical one behind Bahadur's theorem (a boundedly complete sufficient
statistic is minimal), written for conditional expectations given another frame.

Lemma 3 (when the shared part is everything the frame says about the state;
outlined). If L_{x_{t-1} | z_t}: μ ↦ ∫ P(x_{t-1} ∈ · | z_t = z) μ(dz) is
injective, then ρ ≅ τ.

    P(x_{t-1} ∈ · | x_t) = ∫ P(x_{t-1} ∈ · | z_t) P(dz_t | x_t)

is a function of ρ_t; injectivity recovers the posterior P(z_t | x_t), which is τ_t
up to a one-to-one map.

In words: the completeness condition of Hu and Schennach is exactly the condition
under which what a frame shares with other frames equals what it says about the
state. It is therefore the condition under which a JEPA's latent keeps everything
relevant.

Corollary 1 (general case). Under the model and that condition, as λ → 0 the
latent of a frame is a one-to-one function of τ_t: all of what the frame says about
the state, none of the remaining noise.

Corollary 2 (a frame determines the state). If z_t = φ(x_t), then τ_t ≅ z_t and
the latent is the state up to a one-to-one map. This is the case of the earlier
notes, of Hu's "Identification of Unobservables in Observations" and of
rich-observation reinforcement-learning theory.

## 5. The latent world model from the latents (Theorem 3; invokes Hu and Schennach)

In the general case s_t ≅ τ_t is still a noisy measurement of z_t, and three
consecutive latents are three measurements of z_t that are independent given z_t.

Theorem 3 (proposed). Assume the model, s_t = ψ(τ_t) with ψ one-to-one, and
(i) the joint law of (s_{t-1}, s_t, s_{t+1}, z_t) has bounded densities;
(ii) L_{s_{t+1} | z_t} and L_{s_{t-1} | s_{t+1}} are injective;
(iii) for z ≠ z′, P(s_t | z_t = z) ≠ P(s_t | z_t = z′);
(iv) z ↦ p(s_{t+1} | z_t = z) is a C^1 embedding of the state space into L^1.
Then, for actions chosen independently of the frames, the law of
(s_{t-1}, s_t, s_{t+1}) for each value of the actions determines

    p(s | z),     p(z_{t+1} | z_t, a_t),     p(z_t),     and n,

up to a C^1 diffeomorphism h of the state space (z ↦ h(z)). Policies that read
the frames are treated in Section 9 (Theorems 3a and 3b).

Proof idea. For each fixed value y of s_t,

    L_{y; s_{t+1} | s_{t-1}} L_{s_{t+1} | s_{t-1}}^{-1} = L_{s_{t+1} | z_t} D_{y | z_t} L_{s_{t+1} | z_t}^{-1},

with D_{y|z_t} the multiplication by p(s_t = y | z_t). The left side is a function
of the observed law. Uniqueness of the spectral decomposition (Hu and Schennach)
gives the set of eigenfunctions { p(s_{t+1} | z_t = z) } without their labels. By
(iv) two labellings of that set differ by a C^1 diffeomorphism, and the dimension
n is the dimension of the set. Stationarity then gives the transition from
p(s_{t+1} | z_t) = ∫ p(s_{t+1} | z_{t+1}) p(z_{t+1} | z_t) dz_{t+1}.

In words: the three-measurement argument is carried out in the low-dimensional
latent space, where densities exist, where an estimator is feasible, and where, by
Lemma 2 and Proposition 6, its completeness condition can hold at all. The scalar
restriction of the econometric results comes from their labelling step (a known
functional, or monotonicity in the latent). Dropping it leaves an unknown
relabelling, and (iv) is what makes that relabelling smooth. The two
machine-learning papers that apply the theorem to vectors assert this smoothness.

Lemma 5 (smooth relabelling; proved). Let Z ⊂ R^n and Ẑ ⊂ R^m be open, and let
F: Z → L^1 and F̂: Ẑ → L^1 be C^1 embeddings (injective, with injective derivative
everywhere, and homeomorphisms onto their images) with the same image,
F(Z) = F̂(Ẑ). Then h = F̂^{-1} ∘ F: Z → Ẑ is a C^1 diffeomorphism and m = n.

Here F(z) = p(s_{t+1} = · | z_t = z) for one model and F̂ the same for an
observationally equivalent model; the spectral decomposition gives the common
image.

Proof. h is a homeomorphism, as a composition of two. Open subsets of R^n and R^m
that are homeomorphic have n = m (invariance of domain). For smoothness fix z_0 and
ẑ_0 = h(z_0). The range V of DF̂(ẑ_0) is an n-dimensional subspace of L^1, so there
is a bounded linear projection P of L^1 onto V. The map P ∘ F̂: Ẑ → V has an
invertible derivative at ẑ_0, so by the inverse function theorem it has a C^1
inverse G near P F̂(ẑ_0). For z near z_0, h(z) is near ẑ_0 and F(z) = F̂(h(z)), so

    h(z) = G( P F(z) ),

a composition of C^1 maps. The same argument with the roles exchanged gives h^{-1}.

In words: two smooth, one-to-one parametrisations of the same family of emission
densities can differ only by a smooth change of coordinates of the state, and the
number of coordinates is the same. The conclusion is as strong as the assumption
that both models, the true one and the fitted one, are smooth embeddings; that is a
restriction on the model class, as invertibility of the mixing is in the
noise-free theory.

Left: the case where s_t is only approximately a function of τ_t; windows of
latents as measurements when a single latent has too few dimensions for (ii).

Corollary 3 (beliefs). The filtering law b_t = P(z_t ∈ · | s_{≤t}, a_{<t}) is
determined up to the push-forward by h. If a window of frames determines the
state, b_t is a point mass and z_t itself is identified up to h.

Corollary 4 (individual variables). Identifiability theorems for noise-free
temporal models are statements about a transition kernel under a change of
variables, so they apply to p(z_{t+1} | z_t, a_t) up to h.

## 6. The estimator

Stage 1, without a generative model of pixels: the objective of the first note,
whose maximiser tends to a one-to-one function of τ_t (Theorems 1 and 2).
Stage 2, in the latent space: a state-space model fitted to the sequence
(s_t, a_t), or the history-conditioned transition prior used as a filter. In the
general case the transition prior must read the whole past, since the latents are
measurements and not states.

This gives Hu and Schennach's identification an estimator: the part that involves
pixels needs no density model, and the part that needs a density model lives in d
dimensions.

## 7. What is new and what is not, after the search of prior work (6 December)

Search: two background agents, about 41 and 45 lookups; the closest abstracts
fetched again directly. Full account: literature note H in the frontier records.

Published, to be cited and not claimed:

- Theorem 1 for the ordinary information bottleneck with a fixed external target:
  Armstrong, arXiv 2604.26744 (April 2026), with the same averaging over the fibres
  of a sufficient statistic, for every trade-off value. What Theorem 1 adds is the
  case in which the target is the latent of other frames under the same encoder.
- That the sufficiency end of the bottleneck is a minimal sufficient statistic
  (Shamir, Sabato, Tishby 2010), and that relaxing the constraint recovers the
  causal states of a process, for a statistic of the whole past (Still,
  Crutchfield, Ellison, arXiv 0708.1580).
- Theorem 3's decomposition for a vector state from consecutive observations, up to
  an invertible map and without a labelling functional: Li et al., arXiv
  2510.18310, Theorem 1 (no actions; dimension fixed in advance; smoothness of the
  map asserted). With actions and a scalar state: Hu and Shum 2012.
- The objective's reading as a predictive information bottleneck (arXiv
  2605.13013), and two-stage regression for predictive states (Hefny, Downey,
  Gordon, arXiv 1505.05310).

Not found, in order of weight:

1. Proposition 6 with Lemma 2 (b): the three-measurement conditions fail on raw
   observations with observation-specific noise and can hold on minimal sufficient
   statistics. (Searched later the same day, Section 11: published in nearby forms;
   it is no longer counted as not found.)
2. Lemma 3 with Corollary 1: under completeness the latent of a decoder-free
   objective tends to the frame's minimal sufficient statistic for the state, for
   an arbitrary emission. Nearest: arXiv 2609.34375 (Gaussian, injective emission,
   linear dynamics, known dimension).
3. Theorem 2, the bound for each coefficient.
4. Lemma 5, the proof that the relabelling is smooth and that the dimension is
   identified; the two papers that need it assert it.
5. The two-stage estimator as an estimator for this identification.

## 8. Open points

- Theorem 1 within Gaussian posteriors of fixed variance.
- The gap between estimators of the information terms and their exact values.
- Theorem 2 for a whole-past context and Lemma 3 in full; robustness when s_t is
  only approximately a function of τ_t.
- Mixed cases, where a frame determines some coordinates of the state and blurs
  others.
- A policy that reads the noise of a frame makes that noise part of ρ (9.3 (a));
  whether a penalty or a change of context restores the removal is open.
- A policy that reads the hidden state beyond the frames, with memory (9.3 (d)).
- Proposition 9 beyond the idealised model; Proposition 8 was not searched.
- A second reader for every proof here.

## 9. Policies that choose actions by looking at the frames (added 6 December, later)

Section 5 was stated for actions chosen independently of the frames. This section
removes that restriction. Standing: Lemma 6 and Theorem 3a are proved by short
arguments and checked by exact enumeration on a small discrete model
(`.tmp/identifiability-20261205/feedback_checks.py`, `.out`); Theorem 3b combines a
d-separation argument, checked the same way, with the published three-measurement
theorem applied inside each stratum of the action. No second reader.

### 9.1 Three kinds of behaviour policy

What matters is what the policy reads, not whether it reacts.

    (P1)  a_t ~ π(· | τ_{≤t}, a_{<t})          reads the frames through τ only
    (P2)  a_t ~ π(· | x_{≤t}, a_{<t})          reads the frames, their own noise included
    (P3)  a_t ~ π(· | z_{≤t}, x_{≤t}, a_{<t})  reads the hidden state beyond what the frames show

each with private randomness independent of everything else, and with memory of
any length. In words, with the pusher and block example: (P1) a controller that
looks at where the blurred block is; (P2) a pixel policy whose output also changes
with where the random dot happens to be; (P3) a scripted expert that reads the
simulator's exact block position while the camera frame is blurred. When a frame
determines the state, (P3) is the same as (P1).

### 9.2 Lemma 6 (the filter does not depend on the policy)

Write the emission as p(x | z) = k(x) ℓ(T(x), z) (the factorisation that defines
sufficiency of τ = T(x)). Under (P1) or (P2), for every t,

    P(z_t ∈ dz | x_{≤t}, a_{<t}) = B_t(dz; τ_{≤t}, a_{<t}),

    B_t(dz_t; τ_{≤t}, a_{<t}) ∝ ∫ p(z_1) Π_{i≤t} ℓ(τ_i, z_i) Π_{i<t} P(dz_{i+1} | z_i, a_i),

and B_t is the same function for every such policy. Consequently, for every latent
s_t = (function of x_t and of encoder noise) of which τ_t is a function,

    p(s_{t+1} | s_{≤t}, a_{≤t}) = ∫ p(s_{t+1} | z_{t+1}) P(dz_{t+1} | z_t, a_t) B_t(dz_t; τ_{≤t}, a_{<t}),

also the same function for every such policy, the open-loop ones included.

Proof. The joint density of states, frames and actions is

    p(z_1) Π_i k(x_i) ℓ(τ_i, z_i) Π_i π(a_i | x_{≤i}, a_{<i}) Π_i P(z_{i+1} | z_i, a_i).

As a function of the states, the factors k(x_i) and π(a_i | ·) are constants, so
they cancel in the conditional law of the states given (x_{≤t}, a_{<t}). What is
left involves the frames only through τ. Because a_t is drawn from (x_{≤t}, a_{<t})
and private randomness, conditioning on a_t as well changes nothing. For the
second display, P(z_t | s_{≤t}, a_{≤t}) is the average of P(z_t | x_{≤t}, a_{≤t})
over the frames given the latents, and that quantity is already a function of
(τ_{≤t}, a_{<t}), which the latents determine; s_{t+1} depends on the rest only
through z_{t+1}.

In words: what the frames and the past actions say about the current state passes
through the statistics τ and the actions alone, and it is computed by the same
formula whatever the policy read. Frame-specific noise that the policy read acts
as the policy's own coin: it is independent of the state given τ. Example: a pixel
policy that pushes left whenever the random dot is in the left half tells an
observer nothing about the block beyond what the blurred block shows.

Where it fails, with the size of the failure in the exact check (largest change of
a conditional probability against open-loop actions; under (P1) and (P2), with or
without memory, the change is below 3e-15):

- (P3): 1.3e-2. The action is then an additional measurement of the state.
- A latent that drops part of τ, under (P1) or (P2): 6.5e-4 and 4.8e-3. This is the
  statement already in the project document that an incomplete state gives a wrong
  model of actions.

### 9.3 Consequences for the three parts of the theory

(a) What the objective removes. Theorem 1 assumes no model, so it holds as stated:
every maximiser has I(s_t; x_t | ρ_t) = 0. Under (P1), Lemma 1 holds and ρ is a
function of τ as before; Theorems 1 and 2 and Lemma 3 are unchanged. Under (P2),
Lemma 1 fails, because x_t and a_t are dependent given τ_t; ρ_t then contains τ_t
and the part of the noise the policy read, so the guarantee weakens to "nothing
beyond what the policy read". It is tight: take a state (b¹_t, b²_t) with
b¹_t = b²_{t-1} and b²_t a fresh fair bit, a frame that shows both bits and a fair
noise bit u_t, and the policy a_t = b²_t XOR u_t. For λ < 1 the encoders
s_t = (b¹_t, b²_t) and s_t = (b¹_t, u_t) both attain the maximum 1 − λ bits: the
second recovers b²_{t-1} from (u_{t-1}, a_{t-1}). So a maximiser can hold noise
that the policy read. By Lemma 6 such noise is never needed: for an encoder that
keeps all of τ, adding any noise leaves I(s_t; C_t) unchanged and raises the rate.

(b) The second stage. Under (P1) or (P2) the chain rule and Lemma 6 give

    log p(x_{1:T}, a_{1:T}) = Σ_t log p(x_t | τ_t)                     (law of the frame-specific noise)
                            + Σ_t log p(τ_t | τ_{<t}, a_{<t})          (hidden Markov model seen through τ)
                            + Σ_t log π(a_t | x_{≤t}, a_{<t})          (policy).

The three terms have separate parameters. In words: the likelihood of the world
model's parameters is the middle term, and it is the same expression as for
actions set from outside. A state-space model fitted to the sequence of latents by
maximum likelihood, with the actions as inputs, is therefore fitted in the same
way whatever the policy read, with memory of any length. Under (P3) the policy
term involves the state and has to be modelled as a second emission.

(c) Identification.

Theorem 3a (any memory; (P1) or (P2)). Let s_t = ψ(τ_t) with ψ one-to-one, let
h = (s_{<t-1}, a_{<t-1}), and assume sequential positivity for two steps:
P(a_{t-1} = a | h, s_{t-1}) > 0 and P(a_t = a′ | h, s_{t-1}, a, s_t) > 0 almost
surely. Then

    E_h[ p(s_{t-1} | h) p(s_t | h, s_{t-1}, a) p(s_{t+1} | h, s_{t-1}, s_t, a, a′) ]
      = ∫ p_{t-1}(dz_{t-1}) p(s_{t-1} | z_{t-1}) P(dz_t | z_{t-1}, a) p(s_t | z_t)
                             P(dz_{t+1} | z_t, a′) p(s_{t+1} | z_{t+1}),

where p_{t-1} is the law of z_{t-1} in the data. The left side is a function of the
observed law. The right side is the law of three consecutive latents when the two
actions are set from outside, which is the object of Theorem 3. So Theorem 3 holds
with its conclusion unchanged.

Proof. By Lemma 6 each conditional on the left is the hidden Markov model's
predictive law with the filter B; multiplying them and averaging over h is the
filter recursion run backwards. This is Robins's g-formula; Lemma 6 is the
statement that the latent history satisfies sequential ignorability.

In words: from data collected by a policy that looked at the frames, the law that
three consecutive latents would have had under actions set from outside can be
computed, as long as each of the two actions had positive probability given what
the policy had seen. After that the earlier theorem applies. The formula is a
device of the proof; by (b) the estimator needs no such step.

Theorem 3b (reactive policies; (P1), (P2) or (P3); needs only overlap given the
state). Let a_t ~ π(· | x_t, z_t). Then, given (z_t, a_t), the latents s_{t-1},
s_t, s_{t+1} are mutually independent and

    p(s_{t-1}, s_t, s_{t+1} | a_t = a)
      = ∫ p(s_{t-1} | z_t) p(s_t | z_t, a) p(s_{t+1} | z_t, a) p(dz_t | a).

Assume, for each a, the conditions (i) to (iv) of Theorem 3 for this conditional
law, and P(a_t = a | z_t = z) > 0 for all z. Then the three-measurement
decomposition inside the stratum a_t = a,

    L^a_{y; s_{t+1} | s_{t-1}} (L^a_{s_{t+1} | s_{t-1}})^{-1}
      = L_{s_{t+1} | z_t, a} D_{y | z_t, a} L_{s_{t+1} | z_t, a}^{-1},

gives the set of pairs { ( p(s_{t+1} | z_t = z, a), p(s_{t-1} | z_t = z) ) : z }.
The second member does not depend on a, so it labels the states consistently
across the strata. The conclusion of Theorem 3 follows, with one diffeomorphism
common to all actions.

Proof of the independence. The parents of z_{t+1} are (z_t, a_t), so s_{t+1} is
independent of (s_{t-1}, s_t) given them. Every path from s_{t-1} to s_t passes
through z_t as a non-collider; a_t has a single observed parent x_t (and z_t), so
conditioning on it opens no path, and s_{t-1} ⟂ a_t | z_t. Exact check: the three
conditional mutual informations are below 2e-16 nats under (P2) and (P3).

In words: once the action is fixed, the earlier latent, the current latent and the
next latent are again three independent measurements of the current state. Fixing
the action distorts the middle measurement, p(s_t | z_t, a) =
p(s_t | z_t) P(a | s_t) / P(a | z_t) under (P1) or (P2), which the decomposition
tolerates. The eigenfunctions are the action-conditional laws of the next latent,
which is the controlled transition seen through the encoder. This version covers a
deterministic policy of the frame, which Theorem 3a does not, as long as each
action occurs with positive probability in each state.

Memory in Theorem 3b. If a_t also reads (s_{t-1}, a_{t-1}), conditioning on a_t
makes s_{t-1} and s_t dependent given z_t (3.8e-3 nats in the check). Conditioning
on (s_{t-1}, a_{t-1}, a_t) and taking (s_{t-2}, s_t, s_{t+1}) as the three
measurements restores the independence when the policy read the earlier frame
through its latent (below 4e-17) and does not when it read the earlier frame's
noise (2.1e-4). Memory of k steps needs k + 3 latents and an earlier, weaker
instrument. For long memory Theorem 3a is the usable statement.

(d) Not covered. (P3) with memory. A demonstrator's hidden goal, which can be
treated as a static component of the state only if the conditions of Theorem 3 hold
for the enlarged state. Regions where positivity fails: with a state that the
frames determine and a deterministic policy, only the transitions the policy took
are identified, for any method. A latent that retained noise read by the policy
((a) above) would violate the completeness of the outer measurements again
(Lemma 2 (b) in the law with actions set from outside).

### 9.4 What this asks of a dataset

Three questions, in order of importance: what the policy read (recorded frames, or
something the camera did not show); whether the actions varied given what it had
read; whether it read frame-specific noise. A scripted policy that reads the
simulator's state while the frames determine the state is (P1). A human operator
reads the scene, not the camera's noise, with memory: (P1), Theorem 3a. A learned
pixel policy with a stack of k frames can be (P2).

## 10. Decoder-based and decoder-free world models (added 6 December, later)

Standing: Propositions 7, 8 and 10 are exact identities with short proofs;
Proposition 9 is a calculation in an idealised model. The method-design note
(`2026-12-06-method-design-and-implementation-under-the-formulation.md`, Sections
11.1 and 12.1) has the three decoder cases for the case in which a frame
determines the state; this section restates them for the general case and adds
the identities.

### 10.1 Three families

With the true conditional law as transition prior, E KL(q(s_t | x_t) ‖ p(s_t | C_t))
= I(s_t; x_t | C_t), and β = 1 + λ.

    decoder-free:        J^N_β(q)    = I(x_t; s_t) − β I(s_t; x_t | C_t)              ( = J_λ(q) )
    own-latent decoder:  J^D_β(q; 𝒟) = sup_{θ∈𝒟} E log p_θ(x_t | s_t) − β I(s_t; x_t | C_t)
    forecast decoder:    J^F_β(q; 𝒟) = sup_{θ∈𝒟} E log p_θ(x_t | ŝ_t) − β I(s_t; x_t | C_t),   ŝ_t ~ p(· | C_t)

𝒟 is the decoder family. In words: the three differ only in the reward term. The
first rewards information the latent has about its frame; the second rewards how
well a decoder of a given family draws the frame from its own latent; the third
how well it draws the frame from the forecast of the latent.

### 10.2 Proposition 7 (the exact relation)

For every encoder with I(x_t; s_t) finite, write p_q(x | s) for the conditional law
of the frame given its latent. Then

    sup_{θ∈𝒟} E log p_θ(x_t | s_t) = I(x_t; s_t) − h(x_t) − G_𝒟(q),
    G_𝒟(q) = inf_{θ∈𝒟} E KL( p_q(x_t | s_t) ‖ p_θ(x_t | s_t) ) ≥ 0,

    J^D_β(q; 𝒟) = J^N_β(q) − h(x_t) − G_𝒟(q).

Proof. E log p_θ(x | s) = E log p_q(x | s) − E KL(p_q(· | s) ‖ p_θ(· | s)), and
E log p_q(x | s) = −h(x | s) = I(x; s) − h(x).

In words: the decoder-based objective is the decoder-free objective, minus a
constant, minus the misfit of the best decoder of the family to the true law of
the frame given the latent. The misfit depends on the encoder. That dependence is
the whole difference between the two families at the level of the objective.

Corollary 7a (when they are equivalent). If 𝒟 contains p_q(x | s) for every
encoder q of the class, G_𝒟 = 0, and the two objectives have the same value up to
the constant h(x_t) and the same maximisers. Theorems 1 and 2 then hold for the
decoder-based model. This is the claim that the two "implement the same
principle": both maximise a variational lower bound of I(x_t; s_t) − β × rate, the
decoder's being the bound of Barber and Agakov.

Corollary 7b (when the decoder-based model keeps noise). For any encoder q and its
noise-free version q° of Theorem 1,

    J^D_β(q°; 𝒟) − J^D_β(q; 𝒟) = λ I_q(s_t; x_t | ρ_t) − [ G_𝒟(q°) − G_𝒟(q) ].

In words: taking frame-specific noise out of the latent saves λ times the
information the latent held about it, and costs the increase of the decoder
family's misfit. The decoder-based model keeps the noise when the second exceeds
the first. A family that can represent the noise's law without being told its
value has no increase. A Gaussian decoder with a fixed pixel variance cannot draw
"a dot somewhere": its misfit rises by the dot's pixel variance over twice the
decoder's variance.

### 10.3 Proposition 8 (one likelihood, split by sufficiency)

For exogenous actions, in the hidden Markov model with any emission,

    log p(x_{1:T} | a_{1:T}) = Σ_t log p(x_t | τ_t) + log p(τ_{1:T} | a_{1:T}).

(With a policy that reads the frames, 9.3 (b) is the same identity with the policy
term added.) Proof: τ_{1:T} is a function of x_{1:T}, and by Lemma 1 each frame
given its statistic is independent of everything else.

In words: the likelihood of the frames, which a generative world model maximises,
is the sum of two parts with separate parameters. The first is the law of the
frame-specific noise, p(x | τ). The second is the likelihood of a hidden Markov
model observed through the low-dimensional statistics τ, and it contains every
parameter of the world model: p(τ | z), the transition, the initial law. A
generative model fits both parts through its decoder. The two-stage decoder-free
estimator finds the map T by the information objective and fits only the second
part, in the latent space. The identification question is therefore the same for
the two families: the law of the frames determines, and is determined by, the law
of the statistics together with the noise law. They differ in estimation, in
whether p(x | τ) has to be modelled.

This is also where the starting question of this series returns. Identifiability
results for generative models under observation noise assume the noise's form,
most often additive and Gaussian, because the generative route has to write down
p(x | z). The decoder-free route uses only that the noise is specific to its
frame.

### 10.4 Proposition 9 (which content each family keeps; idealised model)

Model: a frame is a tuple of independent components rendered in disjoint regions,
each a one-to-one image of a discrete stationary Markov chain c_t; components of
the noise are independent over time. For a component write H_c = H(c_t),
H^inn_c = H(c_t | c_{t-1}), I_c = H_c − H^inn_c, and V_c for the total variance of
its pixels. Consider encoders that keep or drop each component whole.

    decoder-free:                              value of keeping c = H_c − β H^inn_c
        keep c  ⟺  I_c / H_c > λ / (1 + λ)

    own-latent Gaussian decoder, variance σ_x²:  value of keeping c = V_c / (2σ_x²) − β H^inn_c
        keep c  ⟺  V_c / (2σ_x²) > β H^inn_c

Consequences.

- Decoder-free: a noise component (I_c = 0) is dropped for every λ > 0, and a
  component of the state is kept when its predictable share exceeds λ/(1+λ),
  whatever its size in pixels.
- Gaussian decoder: some σ_x keeps exactly the state if and only if

      max over noise components of V_c / H_c  <  min over state components of V_c / H^inn_c.

  In words: every noise source must carry less pixel variance per nat of entropy
  than every state variable carries per nat of its innovation. A dot redrawn at one
  of a thousand places is cheap to drop (few pixels, 6.9 nats). A large flickering
  region with few configurations is not, and neither is a stochastic state
  variable that occupies few pixels.
- For continuous noise the same decoder keeps every unpredictable direction of the
  frame whose variance v exceeds βσ_x², at 0.5 ln(v / (βσ_x²)) nats (reverse
  water-filling). It separates noise from state by variance only.

### 10.5 Proposition 10 (the forecast decoder, general case)

For every decoder family and every β > 0, with q° of Theorem 1,

    J^F_β(q°; 𝒟) = J^F_β(q; 𝒟) + β I_q(s_t; x_t | ρ_t).

Proof. By (4) at time t−1, x_{t-1} ⟂ (a_{t-1}, x_t) | ρ_{t-1}, so the law of
(s_{t-1}, a_{t-1}, x_t) is the same under q and q°; by Theorem 1 (a) so is the
transition prior, hence the law of (ŝ_t, x_t) and the reward. The rate
I(s_t; x_t | C_t) = I(s_t; x_t) − I(s_t; C_t) falls by I_q(s_t; x_t | ρ_t).

In words: a decoder that is shown only the forecast can never be helped by noise
specific to the frame it has to draw, so the removal holds for any decoder and any
positive weight. This is the statement of Section 12.1 of the method-design note
without the assumption that a frame determines the state. What a restricted
forecast decoder keeps of the state is still weighted by pixels.

### 10.6 When one family is superior

Target: a latent that is a one-to-one function of τ_t (Corollary 1), and from it
the hidden Markov model (Theorem 3).

    family               what its guarantee needs                 where its error lives
    decoder-free         noise specific to its frame; β > 1       estimate of mutual information, in d dimensions
    own-latent decoder   𝒟 can represent the law p(x | s)         model of the frame's law, in pixel dimensions
    forecast decoder     noise specific to its frame; β > 0       same as above for the state's part only

The decoder-free family is superior:

1. When the noise law is outside the decoder family and carries pixel variance
   (Corollary 7b; in the idealised model, when the inequality of Proposition 9
   fails). Its guarantee holds for every emission law.
2. For the identification step: by Proposition 6 the three-measurement argument
   needs latents free of frame-specific noise. A decoder-based latent that kept
   noise does not qualify.

The decoder-based family is superior:

3. When its family represents the noise law, for example clean frames or additive
   Gaussian pixel noise with the decoder's variance. The maximisers are then the
   same (Corollary 7a) and its bound is tight, whereas a contrastive estimate is
   capped at ln N for N samples and entropy estimates assume a shape.
4. When the state is truly hidden and the emission is simple. A generative
   state-space model with a correct emission family and a posterior that reads the
   past is maximum likelihood for the hidden Markov model itself at β = 1: its
   latent is a draw from the filtering posterior of the state, in n dimensions, in
   one stage. The decoder-free latent is τ, a measurement of the state, and τ can
   have many more dimensions than the state: for additive Gaussian noise on a
   curved image manifold, x = g(z) + ε, τ is the projection of the frame onto the
   linear span of { g(z) − g(z_0) }. (Argument, not a theorem.)
5. At a given β, for a state variable whose predictable share is below λ/(1+λ)
   but which is large in pixels. This is by the accident of pixel weighting; with
   an ideal decoder the two families drop the same content.
6. When a model of frames is wanted for itself.

Summary in one sentence: the two families estimate the same hidden Markov model
and, with an unrestricted decoder, maximise the same objective; they come apart
exactly by the misfit G_𝒟(q) of the decoder family to the law of the frame given
the latent, so the generative family is the right estimator when that law can be
modelled (the additive Gaussian noise of classical identifiability theory is the
case where a squared-error decoder is correct), and the non-generative family is
the right estimator when the noise law is unknown and only its independence across
frames can be assumed.

## 11. Prior work for Sections 9 and 10 and for Proposition 6 (searched 6 December, later)

One background agent, about 60 lookups; seven abstracts fetched again directly
(arXiv 2505.12477, 2211.10831, 2603.14131, 2610.00727, 2606.27014, 2605.22691,
1912.01603). Full report: literature note I in the frontier records. Theorem 3a,
Proposition 8 and Corollary 7b's exact form were derived after the search was
launched and were not searched by themselves.

Published, to be cited and not claimed:

- Proposition 7. The reconstruction term as a lower bound of mutual information
  with gap E KL(p(x | s) ‖ decoder): Barber and Agakov; Poole et al., arXiv
  1905.06922, equation 2; Alemi et al., arXiv 1711.00464 (tight if and only if the
  decoder is the true conditional). In the sequential setting with the KL to the
  transition prior: Hafner et al., arXiv 1912.01603, Appendix B, whose equation 12
  is the decoder-free version. Corollary 7a is the "tight if and only if" of these.
- That generative models must encode noise as well as signal when the decoder is
  ideal and there is no rate term: VJEPA, arXiv 2601.14354, Proposition 1.
- The direction of Proposition 9 for linear models without time: Van Assel et al.,
  arXiv 2505.12477 (linear encoders, noise aligned with the augmentation; joint
  embedding is preferable when the noise eigenvalues are large, reconstruction when
  they are small); Balestriero and LeCun, arXiv 2402.11337 (reconstruction fits the
  directions of largest pixel variance); thresholds at which a mode of a linear
  Gaussian autoencoder collapses (arXiv 1911.02469, 2205.04009, 2605.22691).
  Experiments in the same direction: Sobal et al., arXiv 2211.10831 (a JEPA ignores
  noise that changes every step and fails on noise that is fixed); Potapov et al.,
  arXiv 2603.14131 (linear dynamical system). A counterweight: arXiv 2610.00727
  reports that JEPA world models still collapse under distractors.
- Section 9. Hu and Shum (2012; working paper read in part): a scalar hidden
  state, an observed pair of action and observation, feedback limited to one
  period, identification from four consecutive periods if stationary and five
  otherwise; a reactive policy is a special case. Higgins and Jochmans (2025): four
  periods, finite states. Policies that depend on the hidden state, per-action
  invertibility, past and future observations as two views: Tennenholtz, Shalit,
  Mannor, arXiv 1909.03739 (for policy evaluation, discrete). Lemma 6 is assembled
  from classical pieces (the belief state as a sufficient statistic; the
  factorisation theorem; ignorability of a design that depends on observed data
  only).
- Proposition 6. Bahadur's theorem; Hu and Shum's remark that an observed vector
  is first reduced to the dimension of the hidden scalar by known functions; Li et
  al., arXiv 2510.18310, Appendix B ("an operator that maps some functional space
  onto lower dimensions cannot be injective"), used to size windows. None of them
  states the consequence for observations with a part that is noise, and
  arXiv 2503.16865 calls the injectivity "mild".

Not found:

1. Corollary 7b, the removal criterion for a decoder-based objective (about 12
   lookups). Nearest: Denoised MDPs, arXiv 2206.15477, which adds a weight on the
   information taken from frames as a design, without a criterion.
2. Proposition 9 in its sequential form: keep by predictable share against keep by
   pixel variance per nat of innovation, and the inequality under which a
   squared-error decoder can select the state (about 12 lookups).
3. Proposition 10, the forecast decoder, as a theorem (about 6 lookups). Nearest:
   contrastive objectives on past latents (arXiv 2106.07156, 2007.14535).
4. Theorem 3b's route: fix the action, use three consecutive latents, label the
   states by the law of the earlier latent.

Standing of the section as a possible contribution: the identity is textbook, the
feedback case is close to published econometrics, and the necessity statement is
classical in substance. What was not found are consequences that take a few lines
each. The account as a whole (one hidden Markov model, two estimators, the exact
term by which they differ, the content each keeps, and the reduction that
identification needs) was not found in one place.

## 12. One removal theorem for the family of objectives, and notes for the three empirical arms (added 6 December, late)

Occasion: the project lead decided on 6 December (method-design session; wording in
`frontier/records/GUIDANCE.md`) that three arms run in parallel as implementations
of one objective: decoder-free with a contrastive estimate of I(x_t; s_t),
decoder-free with the Gaussian closed form 0.5 logdet(I + Cov(m)/σ²), and the
forecast decoder as the generative implementation; and that the generative arm's
theory "should follow a main theorem of the entire objective and framework" of
this note. Theorem 4 is that theorem for the removal of noise. The rest of the
section checks the statements the empirical plans take from this note and three
derivations of the method-design session. Standing: Theorem 4 and the additive
case of 12.3 are proved by short arguments, no second reader; the numbers are from
`.tmp/identifiability-20261205/arm_thresholds.py`, `.out`.

### 12.1 Theorem 4 (removal of frame-specific noise, for a family of rewards)

Setting of Sections 1 and 2. Let the objective be

    J(q) = R(q) − β · inf_{θ∈𝒫} E KL( q(s_t | x_t) ‖ p_θ(s_t | C_t) ) + Φ( Law(s_{1:T}, a_{1:T}) ),     β > 0,

with a reward R, any family 𝒫 of transition priors, and any term Φ that depends on
the encoder only through the law of the latents and actions (for example a KL of
the latent's marginal to N(0, I)). Define the reward's price of noise

    κ_R = sup over encoders q with I_q(s_t; x_t | ρ_t) > 0 of   [ R(q) − R(q°) ] / I_q(s_t; x_t | ρ_t),

where q° is the noise-free version of q from Theorem 1. In words: the most reward
that is gained per nat of frame-specific information held in the latent.

Theorem 4. For every encoder q,

    J(q°) − J(q) = β I_q(s_t; x_t | ρ_t) − [ R(q) − R(q°) ]  ≥  (β − κ_R) I_q(s_t; x_t | ρ_t).

If β > κ_R, every maximiser satisfies I(s_t; x_t | ρ_t) = 0.

Proof. E KL(q(s_t | x_t) ‖ p_θ(s_t | C_t)) = I(s_t; x_t | C_t) + E KL(p(s_t | C_t) ‖ p_θ(s_t | C_t)).
The second term and Φ depend only on the law of latents and actions, which is the
same under q and q° (Theorem 1 (a), for any finite context). By (2) and Theorem 1
(a), (b), I(s_t; x_t | C_t) = I(s_t; x_t) − I(s_t; C_t) falls by exactly
I_q(s_t; x_t | ρ_t).

In words: the latent of a maximiser is free of frame-specific noise whenever the
coefficient on the KL exceeds what the reward pays per nat of such noise. The
families of objectives differ only in that price:

    reward R(q)                                             price κ_R                         removal for
    I(x_t; s_t)  (decoder-free, exact)                      1                                 β > 1          (Theorem 1)
    sup_θ E log p_θ(x_t | ŝ_t)  (forecast decoder, any 𝒟)   0                                 β > 0          (Proposition 10)
    a function of the law of latents and actions,
      for example I(s_t; C_t)                               0                                 β > 0          (the λ form of Section 1)
    sup_θ E log p_θ(x_t | s_t)  (own-latent decoder, 𝒟)     1 + sup_q [G(q°) − G(q)] / I_q    β > κ_𝒟        (Corollary 7b)

For an unrestricted decoder κ_𝒟 = 1. In the idealised model of 10.4 with a Gaussian
decoder of pixel variance σ_x², κ_𝒟 = max over noise components of
V_c / (2σ_x² H_c), which can be below or above 1. Example: a dot of n pixels and
contrast Δ at one of K places has V = nΔ²(1 − 1/K) and H = ln K, so the own-latent
decoder drops it exactly when β > nΔ²(1 − 1/K) / (2σ_x² ln K); the decoder-free
objective drops it when β > 1 and the forecast decoder for every β > 0, whatever
n, Δ and K.

Scope. (i) The class of encoders must contain q° with q. The class of Gaussian
posteriors with fixed variance, which all three arms use, does not (12.3).
(ii) The data come from actions set from outside or from a policy of type (P1);
under (P2) ρ contains the noise the policy read (9.3 (a)). (iii) The theorem is
about removal. What is kept is not uniform across the family: Theorem 2 covers the
exact decoder-free reward; a restricted decoder keeps state by pixels (10.4, 12.4 c).

### 12.2 What the three arms' reward estimates do to the price

Unproved readings, to be worked out:

- Contrastive estimate, capped at ln N. Model the cap crudely as
  R = min(I(x_t; s_t), ln N). In the idealised model the objective is
  min(Σ_kept H_c, ln N) − β Σ_kept H_c^inn. Below the cap the rule of
  Proposition 9 is unchanged; at the cap no further component with H_c^inn > 0 is
  kept, however predictable. For N = 1024 the cap is 6.93 nats, which a single
  block position on a 32 by 32 grid already reaches. So "selection by predictable
  share is unchanged" holds only while the kept entropy is below ln N.
- Gaussian closed form with a Gaussian transition prior. It is the exact objective
  when the latents are jointly Gaussian. For other content its rule is in terms of
  the correlation r of consecutive means, not of entropies: per latent number, with
  u = Var(m)/σ²,

      L(u) − L(0) = (β/2) ln( 1 + u − r²u²/(1 + u) ) − (1/2) ln(1 + u) + σ²u/2,

  and the number is kept if this is negative for some u. For one binary symmetric
  component with flip probability p (r = 1 − 2p) and σ = 0.1, the two rules give
  different switch points:

      β       exact rule (Proposition 9): keep iff p <      Gaussian form: keep iff p <
      1.05    0.372                                         0.303
      1.10    0.324                                         0.250
      1.20    0.264                                         0.183
      1.50    0.174                                         0.089
      2.00    0.110                                         0.036

  So a known-answer test of Proposition 9 must state its prediction per arm.

### 12.3 The class the arms use: Gaussian posteriors of fixed variance

In this class h(s_t | x_t) is a constant, so with exact entropies

    J^N_β(q) = h(s_t) − β h(s_t | C_t) + const = I(s_t; C_t) − λ h(s_t | C_t) + const.

In words: the objective is a function of the law of the latent sequence alone. It
rewards entropy of the latent at rate 1 and charges entropy that the context does
not predict at rate β, whatever the source of that entropy. Theorem 4's proof does
not apply, because q° leaves the class; and q° has the same latent law as q, so no
objective of this form can prefer it.

Proposition 11 (additive noise in the mean; proved). Let m(x) = m_1(ρ) + g(u) with
g_t = g(u_t) independent of everything else, and compare with the encoder of mean
m_1. Then

    J^N_β(m_1) − J^N_β(m) ≥ λ I(s_t; g_t | C_t) ≥ λ I(s_t; g_t).

Proof. Write s′ = m_1(ρ) + σε and s = s′ + g. Each s depends on the rest only
through its s′, so I(s_t; C_t) ≤ I(s′_t; C′_t). And
h(s_t | C_t) = h(s′_t | C_t) + I(s_t; g_t | C_t) ≥ h(s′_t | C′_t) + I(s_t; g_t | C_t),
because g_t is independent of (s′_t, C_t) and C_t is C′_t plus independent noise.
The last inequality holds because g_t is independent of C_t.

In words: if the encoder adds a function of the dot's place to its mean, in
separate numbers or in the same numbers that code the block, dropping that
function raises the objective by at least λ times the information the latent held
about the dot. Open in this class: noise that enters the mean in another way (as a
multiplier, or selecting between codes), and noise whose law depends on the state.
A general proof has to show that variation of the mean which the context cannot
predict and which does not help prediction is suboptimal; comparing with q° cannot
do it.

### 12.4 Checks of three derivations of the method-design session

a. One loss. Correct: I(x_t; s_t) − β E KL(q ‖ p_θ) = h(s_t) − β NLL_θ + (β − 1) h(s_t | x_t),
and the last term is constant in the class, so the loss is β NLL − h(s_t) up to a
constant. The added 0.5 ‖m_t‖² is, up to a constant, the cross-entropy of the
latent to N(0, I): a term of type Φ, so Theorem 4 is unaffected by it.

b. The stationary point at zero. For jointly Gaussian content with m_t = m_{t-1}
and u = a²/σ², exactly

    L(a) − L(0) = (β/2) ln( (1 + 2u)/(1 + u) ) − (1/2) ln(1 + u) + a²/2
                ≈ λu/2 + a²/2 − (1 + 1.5λ) u²/2.

The coefficient of the fourth-order term is 1 + 1.5λ, not 1 + λ (the second-order
part of the rate term was dropped); at u = 0.001 and λ = 0.1 the exact value is
5.4426e-05, the corrected expansion 5.4425e-05, the earlier one 5.4450e-05. The
conclusion stands: zero is a local minimum if and only if β > 1 − σ², and holding
the content pays above a ≈ 0.34 σ (exact zero crossing at λ = 0.1, σ = 0.1).
Consequence for a schedule that raises β (suggestion 4): the maximisers at the
final β are those of Theorem 4 whatever the schedule. For a block of pure noise
held at variance a², L(a) − L(0) = ((β − 1)/2) ln(1 + u) + a²/2: below β = 1 − σ²
the block is held at variance 1 − β − σ² (0.49 at β = 0.5), and from β = 1 − σ² on
the loss increases in a, so the block is unloaded without a barrier. Predictable
content loaded in the first phase starts beyond its barrier. So a schedule from
below 1 to above 1 is consistent with the theory for content in separate blocks;
it loads noise first and unloads it later. Not shown for mixed content.

c. A selection rule for the forecast decoder (to be added to Proposition 9). In
the idealised model, for a Gaussian forecast decoder of pixel variance σ_x²,

    keep c  ⟺  (V_c − V_c^res) / (2σ_x²) > β H_c^inn,      V_c^res = E Var( pixels of c at t | what the decoder is given ).

Correct in form. One correction: if the decoder is given a sample ŝ_t from the
transition prior, the residual is E Var(· | ĉ_t) with ĉ_t drawn given c_{t-1}
independently of c_t, which is larger than E Var(· | c_{t-1}). For a binary
component that stays with probability 0.9 the residual is 0.148 of a total 0.25
given a sample, against 0.090 given the context, so the reward for keeping it is
0.102 in place of 0.160. The two coincide for noise (never kept) and for
deterministic content (kept whenever it removes any pixel error). A decoder that
is given the prior's parameters, or the context itself, has the smaller residual
and is still covered by Proposition 10.

### 12.5 The planned known-answer tests against the statements

1. Removal (Theorems 1 and 4, Proposition 10). Predicted for exact maximisers, in a
   class closed under q ↦ q°, on data from actions set from outside or a policy of
   type (P1). In the arms' class it is proved for additive noise only
   (Proposition 11), so a probe at chance tests the conjecture that it extends. On
   data from a policy of type (P2) it is not predicted for the noise the policy
   read. For the forecast arm it needs the decoder to receive nothing computed from
   frame t (no skip path, no recurrent state that has seen x_t); then any decoder
   family, fitted variance included, and any β > 0.
2. Keeping (Theorem 2, Corollaries 1 and 2). Proved for the exact decoder-free
   objective with a one-step context. Not proved for the forecast decoder, where a
   restricted decoder keeps random state by rule c, nor for the estimators.
3. Proposition 9, decoder-free rule. The predicted switch is at β = H_c / H_c^inn,
   for exact information terms and components kept or dropped whole. Binary
   symmetric components avoid coarser versions of a component (for flip
   probabilities 0.1, 0.2, 0.3, 0.4 the switch is at β = 2.13, 1.39, 1.13, 1.03).
   The contrastive arm is predicted to follow it only below ln N; the Gaussian arm
   follows the other column of 12.2.
4. Proposition 9, own-latent Gaussian decoder. The boundary V_c/(2σ_x²) = β H_c^inn
   is for a fixed pixel variance, with V_c in the decoder's pixel units; for the
   dot, V = nΔ²(1 − 1/K) and H = ln K. With one fitted variance over D pixels the
   gain of keeping c is (D/2) ln( M_0 / (M_0 − V_c) ), M_0 the squared error without
   c, which is unbounded when c is the last unexplained content: such a decoder
   keeps the dot at every β.
5. Policy variants. (P1): nothing changes. (P2): Lemma 6 predicts that
   p(s_{t+1} | s_{≤t}, a_{≤t}) is the same as under random actions when the latent
   holds τ. (P3) with frames that determine the state is (P1); with blur the
   actions carry information about the state beyond the latents.
6. Blur with a history-conditioned transition prior: Theorems 1 and 4 hold for any
   finite context; Theorem 2's bound is written for one step only.

## 13. The data-collection policy in general (added 6 December, late)

Request of the project lead: state the policy part for the general and practical
case. Terms as fixed at the top of this note: representation s_t, true state z_t,
target representation τ_t, frame-specific noise, data-collection policy.

Setting. a_t ~ π(· | x_{≤t}, a_{<t}) with private randomness: the collector read
the recorded frames and nothing else. This is (P2) of Section 9 with any
dependence on earlier frames; (P1) is its special case.

### 13.1 G1: a frame's noise cannot be forecast

    x_t ⟂ (x_{<t}, a_{<t}, z_{<t}) | τ_t      for every collector of the setting.

Proof. Given z_t, the frame x_t is independent of everything earlier (its noise is
drawn after the past is fixed, and earlier actions do not read it). So

    p(x_t, past | τ_t) = ∫ p(x_t | z_t, τ_t) p(past | z_t, τ_t) p(dz_t | τ_t) = p(x_t | τ_t) p(past | τ_t),

using p(x_t | z_t, τ_t) = p(x_t | τ_t) (sufficiency).

In words: the only part of a frame that the past says anything about is its target
representation. Consequences: (i) for every encoder
I(s_t; s_{<t}, a_{<t}) ≤ I(τ_t; τ_{<t}, a_{<t}), with equality for s_t = τ_t (use G1
and Lemma 6); (ii) as a thing to be predicted, frame-specific noise never earns
anything. An incentive to hold noise can only come from the representation's other
role, as context for the next step.

### 13.2 Where Theorem 1 with τ needs a condition

Theorem 1 applies with τ in place of ρ exactly when x_t ⟂ W_t | τ_t, where W_t now
also contains a_t and everything later. By G1 the past is never the obstacle. The
condition is on the collector:

    (a)   a_t ⟂ x_{≤t} | (τ_{≤t}, a_{<t})      the collector's actions depend on the frames through their targets.

Under (a), Lemma 1, Theorems 1, 2 and 4, and Lemma 3 hold with τ.

Without (a) the conclusion can fail strictly. Example (exact,
`.tmp/identifiability-20261205/collector_reads_noise.py`, `.out`). True state bits
b_t (fresh and fair at each step) and c_t; the frame shows them and a noise bit
u_t with P(u_t = 1) = p; the collector sets a_t = u_t; c_{t+1} = b_t if a_t = 1 and
a fresh fair bit otherwise. Encoders: "state" stores (c_t, b_t); "noise" stores
(c_t, m_t) with m_t = b_t if u_t = 1 and a private random bit otherwise. For
p = 0.2 and λ = 0.1, in nats:

    collector a_t = u_t:           predictive information   rate     objective
        state                      0.1386                   1.3863   +0.0139
        noise                      0.1386                   0.8318   +0.0693
    actions independent of the frame:
        state                      0.1386                   1.3863   +0.0139
        noise                      0.0040                   0.8318   −0.0787

The predictor learned with the "noise" encoder has p(c_{t+1} = m_t | m_t, a_t = 1) = 1.
Under a new policy with a_t = 1 always it is right with probability
p + (1 − p)/2 = 0.6. In words: the collector's reaction to the noise bit tells when
b will matter, so storing b only then is cheaper; the representation then lacks
part of the target, the condition of Lemma 6 fails, and the predictor mistakes
"the action reveals b" for "the action copies whatever was stored". (The tie
example of 9.3 (a) is the case where the two encoders score the same.)

The sentence of 9.3 (a) that such noise "is never needed" is true only for an
encoder that keeps all of τ; an encoder may keep noise in place of part of τ and
score strictly more. And Theorems 3a and 3b assume s_t = ψ(τ_t), which the
objective delivers only under (a) or with the weights below. Corrected here.

### 13.3 A criterion for validity under new actions

For any representation, p(s_{t+1} | s_{≤t}, a_{≤t}) is the law of the next
representation under actions set from outside whenever

    a_t ⟂ z_{≤t} | (s_{≤t}, a_{<t})      for every t

(sequential ignorability given the representation history; the g-formula). Two
sufficient conditions: τ_t is a function of s_t (Lemma 6); or the representation
history holds everything the collector read, a_t ⟂ x_{≤t} | (s_{≤t}, a_{<t}). In
the example the "noise" encoder satisfies neither.

### 13.4 Removing the condition by weights

For a predictor that reads one step back, weight the term of the objective at
time t by

    w_{t-1} = p_0(a_{t-1}) / π(a_{t-1} | x_{≤t-1}, a_{<t-1}),

with p_0 a fixed law of actions dominated by π(· | history) for almost every
history. Under the weighted law of (x_{≤t-1}, a_{t-1}, x_t) the action a_{t-1} is
drawn from p_0 independently of all frames up to t − 1 and the world then makes its
transition. Hence, given τ_{t-1}, the noise of frame t − 1 is independent of
(a_{t-1}, x_t), and by G1 the noise of frame t is independent of
(x_{t-1}, a_{t-1}) given τ_t:

    p_w(x_t, x_{t-1} | τ_t, τ_{t-1}, a_{t-1}) = p(x_t | τ_t) p(x_{t-1} | τ_{t-1}),

which is the step (a) of Theorem 1's proof. So Theorem 1 and Theorem 4 hold for the
weighted objective with τ, for every collector of the setting. A predictor that
reads k steps back needs the product of the k weights of the actions in its
context.

In words: the collector read nothing but recorded frames, so its action
probabilities can be estimated from the data and divided out; under the weighted
data the actions are as if set from outside. It needs the collector to have varied
its actions given what it had seen. Standing: argued as above, no second reader;
the estimate of π from frames and the variance of the weights are practical
matters not treated. In the example, weighting by p_0(a)/1[a = u] is impossible
(the collector was deterministic given the frame); with a collector that follows
the noise bit with probability less than 1 the weights exist.

Not covered: a collector that saw more than the camera recorded ((P3) with frames
that do not determine the state).
