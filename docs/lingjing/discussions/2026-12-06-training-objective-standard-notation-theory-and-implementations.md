# The training objective in standard notation, its theory, and the implementations considered (2026-12-06)

Status: a consolidation, nothing run, nothing approved. It restates in standard
terms what three sessions wrote on 4 to 6 December with improvised labels, records
every implementation that was considered for each term (with its source), and
states the theory in the same notation. Sources: the theory notes of 5 December
(`2026-12-05-causal-identification-levels-for-jepa-world-models.md`, Sections 5
and 5b), the carry-over note (`2026-12-05-carry-over-from-the-novelty-and-framing-session.md`),
and the replies of the session of 4 December on 4, 5 and 6 December (texts in
`.tmp/novelty-framing-20261204/` and that session's transcript). One-number
calculations: `.tmp/identifiability-20261205/objective_checks.out` and
`lambda_checks.out`.

## 0. Labels used earlier and their standard terms

| Label used on 4 to 5 Dec | Standard term | Symbol |
|---|---|---|
| reward, content | mutual information between frame and latent | I(x_t; s_t) |
| what the forecast already had | predictive information between successive latents | I(s_t; s_{t-1}, a_{t-1}) |
| charge, surprise, what the forecast lacked | KL divergence from the posterior to the transition prior | KL(q ‖ p_theta) |
| value and spread of the forecast | mean and variance of the transition prior | mu_theta, sigma_theta^2 |
| weight | KL coefficient, as in a beta-VAE | beta, or lambda = beta - 1 |
| price on scale, budget | KL of the first posterior to a standard normal prior | KL(q(s_1|x_1) ‖ N(0, I)) |
| noise of fixed size | fixed posterior standard deviation | sigma |
| nuisance | observation noise | n_t |
| readable state | the mixing is injective in the state | z_t = phi(x_t) |
| numbers of the state | latent dimensions | d |
| best model | global maximiser | |

## 1. Model

- Data: x_t = g(z_t, n_t). The latent state z_t is a Markov process, possibly
  action-conditioned, with arbitrary transition noise. The observation noise n_t
  has an arbitrary law, enters g arbitrarily (not additively), may depend on z_t,
  and is independent across time given the state. No Gaussian assumption anywhere
  in the data model.
- Assumption on the observation map: g is injective in z, that is z_t = phi(x_t)
  for some phi (a short window of frames may replace one frame). The noise need
  not be recoverable.
- Posterior (encoder): q(s_t | x_t) = N(m_t, sigma^2 I) with m_t = e(x_t) and
  sigma fixed (0.1). A general stochastic encoder q(s_t | x_t) is the class in
  which the theory is stated (Section 4).
- Transition prior (predictor): p_theta(s_t | s_{t-1}, a_{t-1}) =
  N(mu_theta, diag sigma_theta^2), both functions of the sampled previous latent
  and the action.
- Initial prior: p(s_1) = N(0, I).

## 2. Objective

It is the sequential evidence lower bound of a latent dynamics model (as in
Dreamer-type models) with two changes: the reconstruction log-likelihood is
replaced by a mutual-information term that needs no decoder, and the KL
coefficient is slightly above 1.

    maximise   sum_{t=2..T} [ I(x_t; s_t) - beta KL( q(s_t|x_t) ‖ p_theta(s_t|s_{t-1},a_{t-1}) ) ]
               - beta_0 KL( q(s_1|x_1) ‖ N(0, I) )

With the optimal transition prior the expected KL equals the conditional mutual
information I(s_t; x_t | s_{t-1}, a_{t-1}), and because s_t is independent of
s_{t-1} given x_t,

    I(x_t; s_t) = I(s_t; s_{t-1}, a_{t-1}) + I(s_t; x_t | s_{t-1}, a_{t-1}).

So each term of the sum has two equivalent forms:

    I(x_t; s_t) - beta I(s_t; x_t | s_{t-1})  =  I(s_t; s_{t-1}) - lambda I(s_t; x_t | s_{t-1}),   lambda = beta - 1
                                              =  (1 + lambda) I(s_t; s_{t-1}) - lambda I(x_t; s_t).

This is a predictive information bottleneck: keep the information successive
latents share, and pay lambda per nat of everything else the latent takes from
its frame. beta = 1 (lambda = 0) is the plain evidence lower bound, which is
neutral to observation noise in this accounting.

Consequence for implementations (new on 6 December, a correction). Which
coefficient multiplies the KL depends on which mutual information the first term
estimates:

- an estimate of I(x_t; s_t) (total information about the frame) goes with beta;
- an estimate of I(s_t; s_{t-1}, a_{t-1}) (a contrastive term in which the
  forecast must pick the true next latent, a variance ratio between latents and
  forecast errors, or a decoder that reads the forecast) goes with lambda.

The code sketch of 5 December multiplied a contrastive term of the second kind by
1.1. In the one-number Gaussian calculation that keeps a variable only if more
than 0.87 of its variance is predictable one step ahead; with the intended
lambda = 0.1 the threshold is 0.21 (`lambda_checks.out`).

## 3. The terms and the implementations considered

### 3.1 Posterior

- Fixed standard deviation 0.1 added to the encoder's output once; the predictor
  reads the sampled latent, the KL uses the posterior mean as its centre.
  Source: 4 Dec design; kept as the default.
- Alternative, proposed 6 Dec: a learned posterior variance, as in a standard
  variational autoencoder. Reason: the general theorem of Section 4 is stated for
  encoders that may add their own randomness; with a fixed variance it is proved
  only when noise and state occupy separate latent dimensions.
- Why any posterior noise: without it a latent dimension written arbitrarily small
  can still be read exactly, so no dimension is ever unused and the KL has no unit.

### 3.2 KL to the transition prior

    def kl_to_prior(m, mu, logvar_p, sigma=0.1):
        # KL( N(m, sigma^2 I) ‖ N(mu, diag exp(logvar_p)) ), summed over latent dims
        var_p = logvar_p.exp()
        return 0.5 * (((m - mu) ** 2 + sigma ** 2) / var_p
                      - 1.0 + logvar_p - 2 * math.log(sigma)).sum(-1)

- Earlier form (4 Dec, and the manuscript until 5 Dec): prior variance fixed at
  sigma^2, which reduces the KL to the squared error divided by 2 sigma^2. It
  equals the conditional mutual information only for near-deterministic
  transitions and otherwise overcharges: a variable is then kept only if more than
  0.74 of its variance is predictable at beta = 1.1 (0.21 with a learned prior
  variance). Replaced on 5 Dec.
- A Gaussian prior is a modelling choice. For non-Gaussian transitions the KL is
  an upper bound on the conditional mutual information, so the objective is a
  lower bound.

### 3.3 KL to the initial prior

- `kl0 = 0.5 * (m[:, 0] ** 2).sum(-1)` (the KL to N(0, I) up to a constant).
  Source: the anchored-state objective of October, restored on 5 Dec.
- Why needed: for content predicted exactly, the mutual-information term grows
  with the logarithm of the latent's scale while the KL to the transition prior
  stays bounded, so without this term the objective has no maximiser.
- Coefficient: one KL per window of T frames gives a scale that grows with T;
  beta_0 = beta (T - 1) gives a scale near 1 independent of T (6 Dec, proposed).
- No mutual-information term on the first frame: otherwise observation noise
  enters free there and is excluded only for beta above T / (T - 1).
- Alternative, proposed 5 Dec (night) by the session of 4 Dec: the absolute value
  in place of the square (a Laplace prior). The quadratic form is invariant to
  rotations of the latent, so it cannot prefer few active dimensions; the absolute
  value can. It is the candidate for identifying the state's dimension, together
  with a smaller sigma and a smooth encoder. No argument written.

### 3.4 The mutual-information term: three estimators

(a) Contrastive, with the transition prior as the critic. Estimates
I(s_t; s_{t-1}, a_{t-1}); goes with lambda.

    def infonce(mu, logvar_p, s_next):
        # mu, logvar_p: [N, d] prior for each context; s_next: [N, d] sampled next latents
        diff = s_next[None, :, :] - mu[:, None, :]
        logits = -0.5 * (diff ** 2 / logvar_p.exp()[:, None, :] + logvar_p[:, None, :]).sum(-1)
        return math.log(len(mu)) - F.cross_entropy(logits, torch.arange(len(mu)))

- With a fixed prior variance the logits are minus the squared distance over
  2 sigma^2, the form written on 5 Dec.
- Ceiling ln N per comparison.
- Candidates: latents from other recordings and from the same recording. By the
  chain rule the information splits into which recording and which moment within
  it; candidates from one recording only cannot reward content that is constant
  within a recording, which is state. Harder candidates, if needed: frames 1 to 3
  steps away in time. Candidates nearest in latent space were withdrawn on 4 Dec
  (circular).

(b) A pixel decoder that reads the forecast (the sampled latent rolled forward by
the predictor), never the frame's own latent: E log p(x_t | forecast). Estimates,
in pixel units, the information the forecast carries about the frame; goes with
lambda. No ceiling; small objects count little. Source: the anchored-state line,
kept on 4 Dec as one arm.

(c) Gaussian closed forms. Total information: 0.5 logdet(I + Cov(m) / sigma^2),
goes with beta. Predictive information: 0.5 [logdet Cov(s_t) - logdet Cov(s_t -
mu_theta)], goes with lambda. Cheap, no ceiling, exact only for roughly Gaussian
latents (two tight clusters are overrated). Source: 4 Dec; same family as the
minimum-variance term of the content-and-geometry paper.

Limiting case: with unlimited mutual information and no KL to a transition prior,
the maximiser under the initial prior is an isotropic Gaussian in all d
dimensions, which is the Gaussian regulariser (SIGReg) of current JEPA world
models.

### 3.5 Assembly (contrastive version)

    # m: posterior means [B, T, d]; a: actions [B, T-1, da]
    s = m + sigma * torch.randn_like(m)
    mu, logvar_p = predictor(s[:, :-1], a)
    kl = kl_to_prior(m[:, 1:], mu, logvar_p, sigma)          # [B, T-1]
    kl0 = 0.5 * (m[:, 0] ** 2).sum(-1)                        # [B]
    mi = infonce(mu.flatten(0, 1), logvar_p.flatten(0, 1), s[:, 1:].flatten(0, 1))
    loss = -(mi * (T - 1) - lam * kl.sum(1).mean()) + lam0 * kl0.mean()

lam about 0.1; lam0 to be fixed (see 3.3).

### 3.6 What fails without each part (from the session of 4 Dec, 6 Dec)

| Part removed | Failure |
|---|---|
| mutual-information term | collapse to a constant latent |
| KL to the transition prior | everything readable is kept, observation noise included |
| posterior noise | no latent dimension is ever unused; the KL has no unit |
| KL to the initial prior | predictable content inflates without bound and is copied into spare dimensions |

Caveat from the same session: collapse is excluded at the maximiser, not from
every initialisation; a dimension that starts far below sigma is invisible to the
predictor.

## 4. Theory in this notation

Standing of each statement: proved (argument written in the theory note or here),
outlined, or conjectured.

A. Target (outlined; Theorem 1 of the theory note). Under the model and injectivity
in z, every minimal sufficient statistic of x_t for x_{t+1} given a_t is a
bijective function of z_t. No assumption on g, on the noise law, or on the
dynamics beyond the Markov property.

B. Independence of the observation noise for every lambda > 0 (proved 6 Dec, for
stochastic encoders and exact information terms; no linearity, no Gaussianity).
Let q(s | x) be any encoder with randomness of its own, and let
J(q) = I(s_t; s_{t-1}) - lambda I(s_t; x_t | s_{t-1}). Define q°(s | x) as the law
of s given z = phi(x): the same encoder with the frame's noise replaced by a
fresh draw. Because noise is independent across time given the state, the joint
law of (z_{t-1}, z_t, s_{t-1}, s_t) is the same under q and q°, so
I(s_t; s_{t-1}) is unchanged, while I(x_t; s_t) falls from
I(z_t; s_t) + I(x_t; s_t | z_t) to I(z_t; s_t). Hence
J(q°) = J(q) + lambda I(x_t; s_t | z_t). Every maximiser therefore satisfies
I(x_t; s_t | z_t) = 0: given the state, the latent is independent of the frame.
The same replacement does not raise the KL to the initial prior.
Restriction: q° is in general not Gaussian with fixed variance. Within that
family the statement is proved when noise and state occupy separate latent
dimensions and otherwise only bounded (theory note, Section 5b, statement 3).

C. Sufficiency as lambda falls to 0 (outlined). For any fixed encoder q_0 with
finite KL, a maximiser q_lambda satisfies
I_{q_lambda}(s_t; s_{t-1}) >= I_{q_0}(s_t; s_{t-1}) - lambda I_{q_0}(s_t; x_t | s_{t-1}), so the
predictive information of the maximisers tends to its supremum. By the
data-processing inequality the supremum is approached only by encoders that merge
no two states differing in content that is predictable from the past or predictive
of the future. At lambda = 0 observation noise is neither rewarded nor penalised,
which is why the statement is a limit. For fixed lambda > 0 a state variable is
dropped when too little of it is predictable (threshold 0.21 of its variance at
lambda = 0.1 in the one-number Gaussian case).

D. Need for the initial prior (proved by example). Without it the objective is
unbounded in the latent's scale for content predicted exactly.

E. A fixed distribution in a fixed number of dimensions (outlined; Proposition 4
of the theory note). If z lies on a set of dimension n and the encoder is
Lipschitz, a latent that depends on the frame only through z cannot be a
non-degenerate Gaussian in d > n dimensions.

F. Completeness and interventions on actions (proved by example). If the encoder
drops a state variable that the data's actions depended on, the learned transition
differs from the interventional one.

G. From the state as a whole to individual causal variables (outlined). If the
latent mean is a diffeomorphic image of z, identifiability theorems for noise-free
invertible observations apply to the sequence of latents.

Not covered by B and C: the gap between the estimators of Section 3.4 and the
exact information terms; maximisers within the fixed-variance family; the count
of active latent dimensions (information divided by 0.5 ln(1 / (beta sigma^2))
per dimension, not the state's dimension).

## 4b. Published theorems that fit this setting (search of 6 December)

No published theorem covers the whole setting. Nearest, by regime (details and
what was actually read: literature note E in the frontier records, Addendum 3).

- Hu, "Identification of Unobservables in Observations" (arXiv 2212.02585): the
  same question as statement A, the latent's value in each observation, when
  observations are distinct; general case with three conditionally independent
  measurements and a discrete latent. With past, current and next frame as the
  measurements this covers a state with finitely many values.
- Zheng, Liu, Yao, Hu, Zhang (arXiv 2503.16865), Theorem 2: arbitrary noise that
  may depend on the latent and is not invertibly mixed; static, three
  conditionally independent groups, at the level of distributions.
- Hu and Shum 2012; Gassiat, Cleynen, Robin 2016: Markov case at the level of
  distributions, finitely many states.
- Song, Wu, Foster, Krishnamurthy 2024 (arXiv 2405.19269): continuous states,
  random transitions, actions, emissions with disjoint supports; a guarantee for
  control, not identification.
- Contrastive multi-view theorems (Gresele et al. 2019; von Kügelgen et al. 2021;
  Lyu et al. 2022; Yao et al. 2023): the nuisance must be invertibly mixed and the
  content shared exactly between views; they do not fit noise that need not be
  recoverable or a state that changes at random between frames.
- Achille and Soatto 2018, Proposition 3.1: a minimal sufficient statistic is
  maximally invariant to nuisance independent of the task; the nearest relative of
  statement B.

## 5. Where Gaussians appear, and where they do not

- Not assumed: the law of the state, of the transition noise, or of the
  observation noise; linearity of the dynamics or of g.
- Design choices: Gaussian posterior noise, Gaussian transition prior, standard
  normal initial prior. Theorems B and C are stated for exact information terms
  and do not depend on these choices.
- Illustrations only: the one-number Gaussian calculations of thresholds and
  scales.
- Opposed: the Gaussian regulariser of current JEPA world models, which forces the
  latent's distribution to be Gaussian in all d dimensions (statement E).

## 6. Open design choices

1. Fixed or learned posterior variance (3.1).
2. The coefficient pairing of Section 2 in each estimator's implementation.
3. Quadratic or absolute-value initial prior, and its coefficient (3.3).
4. The value of sigma: it sets how much one latent dimension can hold.
5. Candidates for the contrastive term (3.4 a).
6. Forecasts scored at several horizons, against a coarse latent that is closed
   under one-step prediction.
