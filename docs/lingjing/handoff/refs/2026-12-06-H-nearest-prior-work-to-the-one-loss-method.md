# H. Nearest prior work to the one-loss method (fixed-noise encoder, learned transition prior, entropy term)

Date of check: 6 December 2026. Asked for by the session working on the method design (discussion file `docs/lingjing/discussions/2026-12-06-method-design-and-implementation-under-the-formulation.md`).

## Bottom line

1. Every term of the proposed loss is published in a decoder-free latent model. No opened paper has all three terms together with the proposed weights, and no opened paper states the two claims attached to the method (the theorem on observation noise for beta above 1, and that the kept content does not depend on the latent dimension).
2. The closest published loss is TPC (2021). Its "consistency" term is the negative log-likelihood (NLL) of the next latent under a Gaussian transition with learned mean and variance, and its "static predictive coding" term is an InfoNCE whose critic is a Gaussian of fixed variance centred on the frame's own encoding, with no learned critic. Those are our NLL term and our entropy estimator (A). TPC adds a temporal InfoNCE term, a reward head and a recurrent transition, and has no term on the latent's scale.
3. The second closest is VJEPA (January 2026): NLL of a sampled target embedding under a predictor with learned variance, plus beta times KL(posterior || N(0, I)). That is our NLL term and our 0.5 ||m||^2 term. It has no entropy term and relies on an EMA target encoder instead.
4. The identity behind claim (iii), I(x; s) - E_x KL(q(s|x) || N(0, I)) = - KL(q(s) || N(0, I)), is the "ELBO surgery" decomposition. It is written out in InfoVAE (2017), and two 2026 papers (Var-JEPA, JEDI) write it for a JEPA and say the aggregate term is what SIGReg targets. So the identity and its link to SIGReg are published.
5. arXiv 2607.13612 (Arnez and Gomez-Villa) is a theory paper with no experiments. It writes the free energy "KL to the transition prior minus entropy of the noisy latent" under a fixed-noise encoder, which is our loss at beta = 1 without the scale term and with a fixed-variance prior. It uses this only as a reading of the LeJEPA loss: the noise is never injected in training, the entropy is not estimated but assumed held at its maximum by SIGReg, and it says explicitly that it has no beta-weighted trade-off.
6. The recollection of Dreamer v1 in the brief is correct on every point checked. Additions: the critic is a separate learned network (the "state model"), beta = 1 with the KL clipped below 3 free nats for continuous control (0.1 for Atari and DMLab), the contrastive variant still trains a reward model, and the paper reports that reconstruction is better on most tasks.
7. Evidence against the planned weight (reported as found, reading marked as such): every decoder-free method opened that weighs a latent NLL or KL against a term that spreads the latents uses a relative weight of 1 or less, and three report collapse or harm above their setting (TPC, PI-SAC, VJEPA). None of them uses our exact combination, so this is a warning, not a refutation.

## How this was read, and its limits

- Each paper was read from its arXiv LaTeX source bundle (https://arxiv.org/e-print/ID), opened directly as text. Equations and quotations below are copied from the source, not relayed by a summarising tool. Macros were expanded by hand; where a macro mattered it was checked in the paper's own command file.
- "Full" means all sections and appendices were read. "Sections" lists which. "Abstract only" and "search result only" are marked.
- Ten web searches were run for item 6. Search results arrive as a tool's summary; any paper named only from a search summary is listed under "Not verified".
- Our method, for reference (as given in the brief). Per-frame posterior q(s_t | x_t) = N(m_t, sigma^2 I) with m_t = e(x_t) and sigma fixed at 0.1. Learned transition prior p_theta(s_t | s_{t-1}, a_{t-1}), diagonal Gaussian with predicted mean and variance. Maximise sum_t [ I(x_t; s_t) - beta KL(q(s_t|x_t) || p_theta(s_t | s_{t-1}, a_{t-1})) ] - KL to N(0, I), with beta = 1.1. With sigma fixed this is the loss beta NLL_theta(s_t | s_{t-1}, a_{t-1}) - h(s_t) + 0.5 ||m_t||^2. The entropy h(s_t) is estimated by (A) InfoNCE with the posterior as critic, logits -||s_i - m_j||^2 / (2 sigma^2), or with the transition prior as critic; or (B) 0.5 logdet(Cov(m) + sigma^2 I). No decoder, no EMA target, no stop-gradient, no reward.

## 1. Dreamer v1 (Hafner, Lillicrap, Ba, Norouzi; arXiv 1912.01603)

Read: sections. Section 4 "Learning Latent Dynamics" in full, Section 6 "Experiments" in full, Appendix A "Hyper Parameters" and Appendix B "Derivations" in full, and the captions of the two representation-comparison figures. https://arxiv.org/abs/1912.01603

Objective as written. The reconstruction objective is

    J_REC = E_p[ sum_t ( J_O^t + J_R^t + J_D^t ) ] + const
    J_O^t = ln q(o_t | s_t)
    J_R^t = ln q(r_t | s_t)
    J_D^t = - beta KL( p(s_t | s_{t-1}, a_{t-1}, o_t) || q(s_t | s_{t-1}, a_{t-1}) )

In Dreamer's notation p is the representation model (the posterior) and q the transition model (the prior). The contrastive alternative "replaces the observation model with a state model", q_theta(s_t | o_t), and is

    J_NCE = E[ sum_t ( J_S^t + J_R^t + J_D^t ) ]
    J_S^t = ln q(s_t | o_t) - ln( sum_{o'} q(s_t | o') )

where the sum runs over "observations o' of the current sequence batch". In words: the state must be predictable from its own image and not from the other images in the batch.

Derivation (Appendix B). The starting point is an information bottleneck for latent dynamics,

    max I( s_{1:T} ; (o_{1:T}, r_{1:T}) | a_{1:T} ) - beta I( s_{1:T}, i_{1:T} | a_{1:T} )

with i_t the dataset index of the observation. The first term is bounded below by the reconstruction terms, or, for the contrastive form, by "subtract the constant marginal probability of the data under the variational encoder, apply Bayes rule, and use the InfoNCE mini-batch bound": E[ln q(o_t|s_t) + ln q(r_t|s_t)] equals, up to a constant, E[ln q(s_t|o_t) - ln q(s_t) + ln q(r_t|s_t)], which is at least E[ln q(s_t|o_t) - ln sum_{o'} q(s_t|o') + ln q(r_t|s_t)]. The second term is bounded above by the sum of the KL terms.

Facts asked for.
- The critic: q_theta(s_t | o_t) is a separate learned network. "We implement the state model as a CNN and again optimize the bound with respect to the combined parameter vector theta." It is not the posterior, which in Dreamer is recurrent (it conditions on s_{t-1} and a_{t-1}). The appendix says "Distributions in latent space are 30-dimensional diagonal Gaussians"; the paper does not say separately whether the state model's variance is learned.
- beta and free nats: "We do not scale the KL regularizers (beta = 1) but clip them below 3 free nats as in PlaNet." For Atari and DMLab: "scale the KL regularizers by beta = 0.1".
- Rewards: required. J_R is part of J_NCE, and behaviour learning uses the reward model.
- Performance: "pixel reconstruction outperforming contrastive estimation on most tasks"; figure caption: "Pixel reconstruction performs best for the majority of tasks. The contrastive objective solves about half of the tasks, while predicting rewards alone was not sufficient in our experiments." Five seeds per curve. The paper adds that "the amount of information this bound can extract efficiently is limited" (citing McAllester and Stratos).

Against our method.
- Decoder: none in the contrastive variant. Reward: required. Posterior: recurrent, learned variance. Transition variance: learned. beta: 1 with 3 free nats. Scale term: none. Critic: separate learned network. Theorem on observation noise: none. Latent-size claim: none. Experiments: DeepMind Control from pixels, where the contrastive variant loses to reconstruction.

Recollection check: nothing in the brief's item 1 was wrong.

## 2. CVRL (Ma, Chen, Hsu, Lee; arXiv 2008.02430)

Read: full. https://arxiv.org/abs/2008.02430

Objective as written (the "contrastive evidence lower bound", CELBO):

    log p(o_{1:T}, r_{1:T} | a_{1:T}) >= sum_t (
        E_q[ log ( f_theta(o_t, s_t) / sum_{o'_t in O_t} f_theta(s_t, o'_t) ) ]      (contrastive learning)
      + E_q[ log p_theta(r_t | s_t) ]                                                  (reconstruction of the reward)
      - E[ KL( q_phi(s_t | o_<=t, a_<=t) || p_theta(s_t | s_{t-1}, a_{t-1}) ) ]        (dynamics)
    )

So yes: it is the Dreamer ELBO with the image log-likelihood replaced by an InfoNCE lower bound on I(s_t, o_t), with the KL to the learned transition prior kept. The step used is "maximizing the observation likelihood is equivalent to maximizing the mutual information of the state-observation pairs" up to the constant E[log p(o_t)].

- Critic: learned bilinear, f_theta(s_t, o_t) = exp(z_t^T W_theta s_t), z_t an embedding of o_t. Negatives: the other B*T - 1 observations in the batch.
- No coefficient on the KL appears in the paper's equations. (The TPC paper, describing its baselines, says "Dreamer and CVRL clip the KL below 3 nats".)
- Distractors: empirical only. "Natural MuJoCo" with video backgrounds, where CVRL beats Dreamer on all 10 tasks (walker-walk 941.5 against 206.6), and it is behind Dreamer on walker-run and cheetah-run with plain backgrounds. No theorem or formal statement about excluding distractors or observation noise. The TPC paper's comment on CVRL: maximising I(o_t; s_t) "in theory still encourages the model to encode as much information in the observation as possible".
- Latent dimension: no analysis. Stochastic state 30, deterministic state 200.
- Also in the method: a hybrid actor-critic (Dreamer loss plus SAC) and a gradient-based latent MPC.

Against our method. Decoder: none. Reward: required. Posterior: recurrent (RSSM), learned mean and variance. Transition variance: learned. beta: 1, unwritten. Scale term: none. Critic: learned. Theorem on observation noise: none. Latent-size claim: none. Experiments: yes (DMC, natural-background DMC, box pushing).

## 2b. Contrastive Active Inference (Mazzaglia, Verbelen, Dhoedt; NeurIPS 2021; arXiv 2110.10083)

Not in the brief. Found through the Arnez paper's related work. It is the closest published form of "sequential ELBO with the reconstruction term replaced by a mutual-information term, with no reward".

Read: sections. Abstract, Section 3 "Contrastive Active Inference", Section 4 "Model and Algorithm", the list of compared agents, the hyperparameter and baseline tables. https://arxiv.org/abs/2110.10083

Objective as written:

    F = KL[ q(s_t | o_t) || p(s_t) ] - I(S_t; O_t)        (after adding the constant log p(o_t))
    F_NCE = KL[ q(s_t | o_t) || p(s_t) ] - E[ f(o_t, s_t) ] + E[ log (1/K) sum_j exp f(o_j, s_t) ]

"where the dynamics p(s_t) is modelled as p(s_t | s_{t-1}, a_{t-1})". The world-model loss of the proposed agent is J_phi = sum_t F_NCE(s_t, o_t) and nothing else; the baseline table lists "Contrastive Dreamer" as F_NCE + J_R and "Contrastive-AIF" as F_NCE alone. So the world model is trained with no reward and no decoder. Goals are given as preferred observations.

Against our method. Decoder: none. Reward: none in the world-model loss. Posterior: recurrent, q_phi(s_t | s_{t-1}, a_{t-1}, o_t), Gaussian with learned variance. Transition variance: learned (GRU prior). beta: 1. Scale term: none. Critic: learned, f_phi(o, s) = h_phi(o)^T g_phi(s). Theorem on observation noise: none. Latent-size claim: none (latent 30, GRU 200). Experiments: MiniGrid, Reacher, Distracting Reacher.

## 3. arXiv 2607.13612, "The SIGReg Objective as Variational Free Energy: A Theoretical Active-Inference Account of JEPA World Models" (Arnez, Gomez-Villa)

Read: main text in full (abstract to the end of the limitations section). Appendix: the start of the proof development (teacher-forced case), the start of the state-epistemic section, the positioning appendix and the Lean verification appendix. Not read line by line: the autoregressive and MPC error bounds, the expected-free-energy term calculations, the figures. The whole file was also searched for "beta", "cross-entropy", "N(0", "dimension", "over-complete", "experiment". https://arxiv.org/abs/2607.13612

What the paper is. Theory only. First author's footnote: "Empirical validation of its predictions is left to separate work." The algebra is checked in Lean 4.

The objective, as written.
- Fact 1 (free energy): F = KL( q_phi(s_t | x_t) || p_xi(s_t | s_{t-1}, a_{t-1}) ) - E_q[ log p(x_t | s_t) ]. "Replacing the intractable decoder by a mutual-information term and adding log p(x_t) yields the equivalent MI-form F+ = KL(q_phi(s_t | x_t) || p(s_t)) - I(S_t; X_t)".
- Fact 2 (constant-noise encoder): Z = f_phi(X) + eps, eps ~ N(0, sigma_noise^2 I_d), so the conditional entropy is the constant C_e = (d/2) ln(2 pi e sigma_noise^2), I(Z; X) = h(Z) - C_e, and argmax_phi I(Z; X) = argmax_phi h(Z).
- Gaussian bridge: for q = N(mu_q, eps I) and p = N(mu_p, sigma^2 I), KL(q || p) = ||mu_q - mu_p||^2 / (2 sigma^2) + (d/2)(eps/sigma^2 - 1 - ln(eps/sigma^2)). So with a fixed-variance prior the KL is the squared prediction error plus a constant.
- Definition 3 (the "SIGReg-modular free energy"): F_SIG = ||z-hat_t - z_t||^2 / (2 sigma^2) + C_KL - lambda I* [ 1 - SIGReg_T(A, {z_n}) ], described as "the AIF reading of the LeJEPA objective L = ||z-hat_t - z_t||^2 + lambda_SIG SIGReg_T(A, {z_n})" with lambda_SIG = 2 sigma^2 lambda I*.
- Theorem 1 (taking lambda = 1): if SIGReg is satisfied exactly, p_Z = N(0, (c/d) I_d), then h(Z) equals its maximum h*(c, d) = (d/2) ln(2 pi e c / d), F_SIG = F+, and F+ >= - ln p(x). The proof sketch starts "From the MI-form F+ = KL(q_phi || p_xi) - h(Z) + C_e".

Answers to the brief's questions.
- Is the encoder noise fixed, and is it used in training? Fixed, and it is an interpretation only. "The constant-noise model is an interpretive device, not a claim about deployed systems. Deployed JEPAs inject no observation noise". The encoder and predictor are deterministic.
- Learned predictive prior with a KL or NLL? The transition prior is p(z_tau | z_{tau-1}, a_{tau-1}) = N(P_xi(z_{tau-1}, a_{tau-1}), sigma^2 I_d) with fixed isotropic sigma^2. The KL reduces to squared error. No learned variance, no NLL beyond squared error.
- A coefficient like beta? No. The related-work section says so directly: "our informativeness term is a single entropy quantity h(Z) rather than a beta-weighted IB trade-off whose curve must be recovered; we maximise one entropy under a distributional constraint, not a two-term information trade-off." The only beta in the paper is a planning-cost weight (goal cost plus beta times ensemble variance).
- Latent dimensions switching off, unknown intrinsic dimension, dependence on latent size? Nothing on dimensions switching off. The target is isotropic in all d dimensions. The case of a latent larger than the world's state is named as an open problem for identifiability: "LeWorldModel (d = 192), is strongly over-complete (d >> n). In that regime the embedding has far more dimensions than the world has latent degrees of freedom, so driving the embedding to an isotropic Gaussian does not by itself fix which subspace carries the recovered latent."
- Experiments? None.
- Does it state "entropy of the noisy latent minus cross-entropy to N(0, I) equals minus KL(marginal || N(0, I))", or read SIGReg as that KL? Not found in the main text or by search of the file. SIGReg is read as enforcing the maximum-entropy distribution at fixed total variance, so that the entropy term becomes a constant ("once enforcement succeeds, the informativeness is not estimated but guaranteed to equal the constant I*"), and as supplying "the implicit Gibbs prior".

Two further points that bear on our design.
- The paper ranks four stand-ins for h(Z) by whether they bound it from above or below (Proposition 2 and Table 2): VICReg and LogDet "bound h(Z) from above", PairDist (Kolchinsky and Tracey's pairwise-distance mixture-entropy bound) "bounds it from below". The introduction gives the reason: "Maximising an upper bound provides no guarantee that the true entropy increases, since the optimiser can inflate the proxy without increasing h(Z), whereas increasing a lower bound is safe." Our estimator (B), 0.5 logdet(Cov(m) + sigma^2 I), is the Gaussian upper bound on h(s); our estimator (A) is a lower bound on I(x; s) and so on h(s) up to the constant. On this paper's argument (A) is the safe one and (B) is not. This is the paper's argument, not a measurement.
- Notation slip in the source: Fact 1's MI-form is written with a prior p(s_t) and the proof of Theorem 1 with the transition prior p_xi. The intended object is the transition prior.

Against our method. Decoder: none. Reward: none. Posterior: per frame, fixed noise, but only as an interpretation (nothing is sampled in training). Transition variance: fixed. beta: none, lambda = 1. Scale term: none separate; scale is fixed by the SIGReg target N(0, (c/d) I). Entropy: assumed pinned, not estimated. Theorem on observation noise: none (observation noise is not modelled; the "noise" is the encoder's). Latent-size claim: none, the over-complete case is listed as open. Experiments: none.

## 4. Variational and probabilistic JEPA papers

### VJEPA and BJEPA (Huang; arXiv 2601.14354; ICML 2026 per search result)

Read: sections. Abstract, introduction, Section 4 (probabilistic predictive model, inference model, variational objective, training procedure, prediction, collapse avoidance) in full, Section 7 "Information-Theoretic Analysis" in full, Section 8 (BJEPA factorisation, architecture, training and inference), Section 9 (toy experiment) in full, the discussion, the appendix proof of Proposition 1, and the appendix with the toy experiment's models and hyperparameters. Not read: Sections 5 and 6 (dynamical-system and control theorems), the HMM, Kalman and particle-filter appendices, the long proofs of Theorems 1 and 3. https://arxiv.org/abs/2601.14354

Objective as written:

    L_VJEPA = E_x E_{Z_T ~ q_theta'(. | x_T)} [ - log p_phi(Z_T | Z_C, xi_T) ] + beta E_x KL( q_theta'(Z_T | x_T) || p(Z_T) )

"where p(Z_T) is a fixed prior (e.g. N(0, I)) and beta > 0 controls the strength of regularization". Z_C = f_theta(x_C) is a deterministic context embedding, xi_T is side information about the target, and q_theta' is "an amortized inference distribution using the (EMA) target encoder ... which may be instantiated as a diagonal Gaussian whose mean and variance are parameterized by f_theta'(x_T)". The predictor is, for example, N(mu_phi(Z_C, xi_T), Sigma_phi(Z_C)).

- NLL of the target embedding under a predictive Gaussian with learned variance: yes. The appendix explains that the target must be sampled, not set to its mean, or the predictor's variance collapses to zero.
- A KL: yes, of the target posterior to a fixed N(0, I). There is no KL written to the transition prior as such; the NLL of a posterior sample is the cross-entropy part of that KL.
- Encoder noise: learned variance in the experiments ("the mean parameters are updated via EMA ... while the variance parameters are learned directly via gradient descent on the KL regularization term"). A constant variance is mentioned as an option ("or set to be constant") and not used.
- Decoder: none. "we do not optimize an observation-level reconstruction objective".
- Anti-collapse: EMA target encoder (decay 0.99) plus the KL term. Theorem 1 ("No Collapsed Global Optimum under Target Diversity") assumes the target-encoder distributions differ across targets; the paper says the KL regulariser "is not the main source of the strict gap".
- beta = 0.01 in the experiment. Limitation stated: "If regularization is too strong, the representation collapses; if too weak, the variance estimates become uncalibrated."
- Observation noise. Proposition 1 ("Invariance to Nuisance Variability"): with the observation split into a signal S and a nuisance N independent of the future target, "the VJEPA objective is invariant to representations that discard N provided they preserve the mutual information with the future ... Consequently, VJEPA admits minimal sufficient statistics". The proof compares Z = (s, n) with Z = s and shows the two have the same loss. The paper's own gloss: VJEPA "allows the representation to be minimal ... whereas reconstruction-based objectives force the representation to be maximal". So it proves that discarding the nuisance costs nothing, not that the optimum discards it.
- Experiment: one toy, a linear-Gaussian "Noisy TV" system (observation dimension 20, signal dimension 4, a distractor that is an AR(0.9) process scaled up to 8 times). Linear models. Probe R^2 of the signal at the largest distractor scale: VAE 0.50, pixel-predictive 0.58, JEPA with VICReg 0.93, VJEPA 0.87, BJEPA 0.84 (test). The hyperparameter table lists a single random seed (111), although the text speaks of stability "across seeds".
- Latent size: "we set the latent dimension equal to the true signal dimension (D_z = D_s = 4)" in order "to impose a hard trade-off". No study of other sizes.
- BJEPA: L_BJEPA = L_VJEPA + gamma KL( p_like(Z_T | Z_C) || p_struct(Z_T) ), gamma = 0.1, and a product of the learned predictor with a prior at inference.

Against our method. Decoder: none. Reward: none. Posterior: per frame for the target, learned variance, from an EMA encoder; the context encoder is deterministic. Transition variance: learned. beta: 0.01, and it multiplies the KL to N(0, I), not the NLL. Scale term: yes, the KL to N(0, I) is the same object as our 0.5 ||m||^2 term when the variance is fixed. Entropy or mutual-information term: none. EMA: required. Theorem on observation noise: an "admits" statement only. Latent-size claim: none. Experiments: one linear toy.

Reading: if VJEPA's posterior variance were held constant, its loss would be NLL + beta 0.5 ||m||^2 plus a constant, which is our loss without the entropy term and with the weight on the other term.

### Var-JEPA (Gogl, Yau; arXiv 2603.20111)

Read: main text through Section 3 in full, the simulation study, the tabular experiments summary, the discussion; the appendix only by keyword search. https://arxiv.org/abs/2603.20111

Objective as written. A generative model with decoders, p(s_x) p(z) p(x | s_x) p(s_y | s_x, z) p(y | s_y), priors N(0, I) on s_x and z, a learned conditional prior p_theta(s_y | s_x, z) = N(mu(s_x, z), Sigma(s_x, z)), posteriors with learned mean and covariance. The loss is a weighted negative ELBO:

    L = a_rec ( - E log p(x | s_x) ) + a_gen ( - E log p(y | s_y) )
      + a_sx KL( q(s_x | x) || p(s_x) ) + a_z E KL( q(z | s_x) || p(z) )
      + a_sy E KL( q(s_y | s_x, z, y) || p_theta(s_y | s_x, z) )

all weights 1 by default.

- The identity for claim (iii) is here, attributed to Hoffman and Johnson 2016: E_x KL( q(s_x | x) || N(0, I) ) = KL( q(s_x) || N(0, I) ) + I_q(x; s_x). The paper describes SIGReg as a way "to match the aggregated embedding distribution to N(0, I)" and studies "SIGReg as an explicit aggregated-distribution regularizer".
- Decoders are needed: "Removing reconstruction terms (variant G) causes representational collapse" (probe accuracy 0.571). Adding SIGReg to that variant (variant H: KL terms plus SIGReg, no decoders) gives 0.834, against 0.996 for the full ELBO. Variant H is a decoder-free model with a KL to a learned conditional prior, a per-sample KL to N(0, I), and an aggregate Gaussian regulariser. It is the nearest experimental configuration to ours in this paper, and it is 16 points below the version with decoders, on a synthetic task.
- No EMA in Var-JEPA. Experiments: a synthetic simulation and tabular data.
- No theorem on observation noise. The introduction takes the opposite position on decoders: "our view makes precise when reconstruction is a useful regularizer". No latent-size analysis (a sensitivity sweep over transformer width only).

Against our method. Decoder: required. Reward: not applicable. Posterior: learned covariance. Transition (conditional prior) variance: learned. beta: all weights 1. Scale term: per-sample KL to N(0, I), which by the identity above penalises I(x; s_x) as well as the aggregate mismatch, the opposite sign on the mutual information from ours. Theorem on observation noise: none. Latent-size claim: none.

### S-JEPA, "A Stochastic Latent Variable Generalization of Joint-Embedding Predictive Architectures" (Giakoumoglou, Giakoumoglou, Stathaki; arXiv 2611.09302)

Read: abstract, method, related work; appendix by keyword search. https://arxiv.org/abs/2611.09302

L = E_q[ || sg(s_y) - g_phi(s_x, z) ||^2 ] + beta KL( q_psi(z | s_x, s_y) || p_theta(z | s_x) ). The stochastic variable is the auxiliary code z of the predictor, not the state. Masked image prediction, not a world model. Posterior and prior both have learned variance. "sg is the stop-gradient ..., retained on the EMA target encoder"; the paper says of EMA "we do not claim it is made redundant". beta = 0.010 by default. No decoders. Not close to ours beyond "KL of a posterior to a learned conditional prior with no decoder".

### JEDI (Lim, Shah, and others; arXiv 2605.13013)

Read: abstract, Section 2 (theory), Section 3 (method), and in the appendix the definitions of the terms and the paragraph "Relation to VICReg and LeJEPA". https://arxiv.org/abs/2605.13013

- Writes the JEPA loss as a KL to a learned transition prior: L_JEPA = E[ KL( q_phi(z_2 | x_2) || p_theta(z_2 | z_1) ) ], and derives - L_JEPA = I(X_1; X_2) - I-hat(X_1; Z_1) - I-hat(X_2; Z_2) + R_1 - G, with R_1 = E KL( q(z_1 | x_1) || p(z_1) ).
- States the same decomposition as Var-JEPA: R_1 = I_q(X_1; Z_1) + KL( q(z_1) || p(z_1) ), and "When p(z_1) = N(0, I), this aggregate term encourages the representation distribution to be centered, non-collapsed, and isotropic. This is closely related in spirit to ... the SIGReg regularizer used in LeJEPA".
- The method itself does not optimise R_1 ("we do not directly optimize the exact KL regularizer"). It is a latent diffusion world model for Atari with a deterministic encoder, stop-gradient on the target latent, and a reward and termination head.

No paper named "BJEPA" other than the BJEPA inside the VJEPA paper was found.

## 5. PC3 and TPC

### PC3 (Shu, Nguyen, Chow, Pham, Than, Ghavamzadeh, Ermon, Bui; arXiv 2003.01086)

Read: Section 3 (information-theoretic analysis), Section 4 (the three losses), Section 5 (experiments) in full; appendix training details and architectures. Not read: introduction, background, related work, proofs. An earlier note (D, 3 December) read this paper through a summarising tool; this reading is from the source. https://arxiv.org/abs/2003.01086

Losses as written. With encoder E and latent dynamics F:

    l_cpc(E, F)  = E (1/K) sum_i ln [ F(E(x_{t+1}^i) | E(x_t^i), u_t^i) / (1/K) sum_j F(E(x_{t+1}^i) | E(x_t^j), u_t^j) ]
    l_cons(E, F) = E ln F( E(x_{t+1}) | E(x_t), u_t )
    overall:  max_{E, F}  lambda_1 l_cpc + lambda_2 l_cons - lambda_3 l_curv

The critic of the InfoNCE is the latent dynamics density: "exp f(z_{t+1}, z_t, u_t) := F(z_{t+1} | z_t, u_t)".

- Fixed noise: "we add Gaussian noise eps ~ N(0, sigma^2 I) with fixed variance to the next-state encoding E(x_{t+1})". Stated reasons: the consistency term "can increase arbitrarily simply by collapsing the latent space"; with noise it is bounded, l_cons <= -(n_z / 2) ln(2 pi e sigma^2); and "Since the noise variance sigma^2 is fixed, l_cpc can only be maximized by expanding the latent space. By tuning the noise variance sigma^2 as a hyperparameter, we can balance the latent space retraction encouraged by l_cons with the latent space expansion encouraged by l_cpc".
- Weights: "Latent noise eps = 0.1 and lambda_1 = 1 across all domains without any tuning"; lambda_2 = 1 after a grid over {0.5, 0.75, 1}; lambda_3 = 7 after a grid over {1, 3, 7}.
- Dynamics variance: fixed. The architecture section says the dynamics network outputs "a vector (for PC3) or a Gaussian distribution (for PCC and SOLAR)", that is, a mean only. The value of the variance is not stated in the sections read. (The paper's counterexample showing that the contrastive term alone does not give consistent dynamics uses a learnable variance, but that is an illustration.)
- Term on the latent's scale: not as such. There is an "Additional loss ||(1/N) sum_i z_i||_2^2 with a very small coefficient of 0.01, which is used to center the latent space around the origin", plus weight decay 1e-3. Scale is otherwise set by the balance above. The ablation table reports the latent map size (1/N) sum ||z_i||^2: 16.2 for the full model, 101.52 without the consistency term, 0.04 without the noise.
- Unused latent dimensions: no analysis. Latent dimension is 2 for the planar system, small for the others.
- Encoder deterministic, per frame, Markovian. No reward: control is iLQR toward a goal encoding.

Against our method. Decoder: none. Reward: none. Posterior: per frame, fixed noise (on the target encoding only). Transition variance: fixed. beta: NLL weight 1 against an expansion weight 1. Scale term: a centring penalty on the batch mean only. Entropy estimator: InfoNCE with the transition as critic (our variant "transition prior as critic"). Theorem on observation noise: none; Lemma 1 bounds predictive suboptimality by a mutual-information gap. Latent-size claim: none. Experiments: four pixel control domains. Extra: a curvature penalty for locally linear control.

### TPC (Nguyen, Shu, Pham, Bui, Ermon; arXiv 2106.07156)

Read: introduction, motivation, Section 3 (model, theory, practical details) in full, all of the experiments, related work, conclusion; appendix hyperparameters. Not read: the proof of Lemma 1, the behaviour-learning section. https://arxiv.org/abs/2106.07156

Losses as written. Deterministic encoder E, recurrent transition F(s_t | s_<t, a_<t) (an RSSM), reward model R.

    l_tpc   : InfoNCE lower bound on I( E(O_t) ; E(O_<t), A_<t ), critic tied to the dynamics, exp f = F(s_t | s_<t, a_<t)
    l_cons  = sum_t E ln F( E(o_t) | E(o_<t), a_<t )
    l_spc   : "a lower bound for I(E(O_t); O_t) where we employ a Gaussian distribution N(E(O_t) | E(O_t), sigma I) as our choice of variational critic ... our variant keeps the variance sigma fixed so that the static predictive coding objective solely serves the role of encouraging map expansion"
    l_reward = sum_t E ln R( r_t | E(o_t) )
    overall:  max  lambda_1 l_tpc + lambda_2 l_cons + lambda_3 l_spc + lambda_4 l_reward

- Why the static term exists: PC3's noise trick was "insufficient" at this scale, so the static term was added. Ablation: without it training is unstable from "the map collapsing problem"; with only the static term the agent "fails across all three tasks".
- Weights: "lambda_1 = 1, lambda_2 = 0.1, lambda_3 = 1, lambda_4 = 1. We use a fixed Gaussian noise eps ~ N(0, 0.2^2) to add to the future latent code when computing temporal CPC ... and also use 0.2 as the fixed variance in static CPC." Grid for lambda_2: {0.05, 0.1, 0.2}, with the footnote "Larger values of lambda_2 lead to representation collapse."
- Dynamics variance: learned. "assume the dynamics outputs s-hat_t ~ N(mu_t, sigma_t^2)". Latent state dimension 30, recurrent state 200.
- Term on the latent's scale: none. Unused latent dimensions: no analysis.
- Theory. Lemma 1: for an encoder E* that maximises the temporal mutual information and predicts reward, no auxiliary encoder E' lets a policy do better. The gloss: any excess information "must be temporally-unpredictive ... neither predictable from the past nor predictive of the future". The paper then limits the claim: "TPC does not actively penalize the encoding of nuisance information ... However, if the representation space has limited capacity to encode information about o_t (e.g., due to dimensionality reduction, a stochastic encoder, or an explicit information bottleneck regularizer), TPC will favor temporally-predictive information over temporally-unpredictive information". That last sentence is the nearest published statement to the content of our theorem, and it is a remark without proof.
- Experiment relevant to noise: backgrounds drawn at random each time step are not reconstructable from the TPC representation while the agent is; with natural video backgrounds (which are predictable) the paper says its theory does not explain the result.

Against our method. Decoder: none. Reward: required (lambda_4 = 1). Posterior: deterministic per-frame encoder with fixed noise added. Transition: recurrent, learned variance. beta: the NLL weight is 0.1 against expansion weights of 1 and 1, with collapse reported above 0.2. Scale term: none. Entropy estimator: the static term is our estimator (A) in its fixed-variance Gaussian form; the temporal term is the "transition prior as critic" variant. Theorem on observation noise: Lemma 1 as above, about a different objective, not a statement about the optimum excluding noise. Latent-size claim: none. Experiments: DMC, natural and random backgrounds.

Reading: our loss with estimator (A) is, term by term, TPC's consistency term plus TPC's static term, with the weights changed from (0.1, 1) to (1.1, 1), the 0.5 ||m||^2 term added, and the temporal term, the reward head and the recurrence removed.

## 6. Search for the combination, and for bottleneck arguments about observation noise

Ten searches were run (queries in the last section). Nothing was found that combines a decoder-free latent world model or JEPA, a fixed-variance stochastic encoder, a KL or NLL to a learned transition prior, and a claim that unused latent dimensions fall to the prior or that the representation does not depend on the latent dimension. What was found, by topic:

### The mutual-information estimators

- Poole, Ozair, van den Oord, Alemi, Tucker, "On Variational Bounds of Mutual Information" (arXiv 1905.06922). Read: the subsection "Structured bounds with tractable encoders". "InfoNCE with a tractable conditional": "An optimal critic for I_NCE is given by f(x, y) = log p(y | x), so we can simply use the p(y | x) when it is known. This gives us a lower bound on MI without additional variational parameters: I(X; Y) >= E[ (1/K) sum_i log ( p(y_i | x_i) / (1/K) sum_j p(y_i | x_j) ) ]". With p(y | x) = N(m(x), sigma^2 I) this is our estimator (A) exactly. The same subsection gives the leave-one-out upper bound (the same expression with the positive removed from the denominator), so the two "sandwich MI without introducing learned variational distributions". The paper also notes that the InfoNCE bound cannot exceed log K.
- Kolchinsky, Tracey, Wolpert, "Nonlinear Information Bottleneck" (arXiv 1705.02436). Read: the paragraph defining the estimator. With "a simple homoscedastic noise model: Sigma_theta(x) = sigma^2 I", the estimate of I(X; M) is I-hat = - (1/N) sum_i log (1/N) sum_j exp( - ||f_theta(x_i) - f_theta(x_j)||^2 / (2 sigma^2) ). This is estimator (A) with means in place of noisy samples. There it is minimised (to compress), and sigma^2 was trainable.
- CorInfoMax (Ozsoy, Hamdan, Arik, Yuret, Erdogan; arXiv 2209.07999). Read: the objective equations. J(z1, z2) = log det(R_z1 + eps I) + log det(R_z2 + eps I) - (2 / eps) E ||z1 - z2||^2, from a "log-determinant entropy" h_LD(x) = 0.5 log det(R_x + eps I) + (r/2) log(2 pi e). This is our estimator (B) with a fixed-variance, identity-mean predictor, for two augmented views.
- Yu, Chan, You, Song, Ma, "Maximal Coding Rate Reduction" (arXiv 2006.08558). Read: the rate formula only. R(Z, eps) = 0.5 log det( I + (d / (m eps^2)) Z Z^T ), the rate of a Gaussian source at fixed distortion eps. Same functional as (B) up to constants.
- Shwartz-Ziv, Balestriero, Kawaguchi, Rudner, LeCun (arXiv 2303.00633): a "VICReg + LogDet" variant exists (keyword search only).

### The aggregate-KL identity

- InfoVAE (Zhao, Song, Ermon; arXiv 1706.02262). Read: the section "The InfoVAE Model Family". L_InfoVAE = - lambda KL( q(z) || p(z) ) - E_{q(z)} KL( q(x | z) || p(x | z) ) + alpha I_q(x; z), shown equivalent to E log p(x | z) - (1 - alpha) E KL( q(z | x) || p(z) ) - (alpha + lambda - 1) KL( q(z) || p(z) ). At alpha = 1 the per-sample KL disappears and only the aggregate KL remains: adding the mutual information to the per-sample KL to N(0, I) leaves KL(aggregate || N(0, I)). The paper notes the mutual information must be bounded and that "simply ensuring that q(z | x) does not have vanishing variance is sufficient", which is the role our fixed sigma plays. InfoVAE has a decoder.
- Var-JEPA and JEDI (above) state the identity for a JEPA and tie the aggregate term to SIGReg.

### Bottleneck arguments about removing noise or irrelevant content

- Denoised MDPs (Wang, Du, Torralba, Isola, Zhang, Tian; arXiv 2206.15477). Read: abstract, Section 3 in full, the appendix loss derivation and discussion. It has a decoder. Latents are split into x (controllable and reward-relevant), y and z (the rest); observation and reward are reconstructed from all three. The idea: among models that fit, take the one whose x is "least informative of s", by adding c I(x; s | a). Since "I(x; s | a) = min_theta L_KL-x", the result is

      min  L_recon + (1 + c) L_KL-x + L_KL-y + L_KL-z,     in practice   L_recon + alpha ( L_KL-x + beta L_KL-y + beta L_KL-z ),  alpha in {1, 2}, 0 < beta <= 1.

  So the KL of the signal latent to its transition prior gets a weight above that of the noise latents. This is the same lever as our beta above 1, in a model with a decoder, extra latents to hold the noise, and reward and action structure to define the signal. What it proves: nothing as a theorem. No theorem, proposition or lemma environment appears in the source. The claims are that the structure "inherently guarantees all useful information in the x latent variable" and that "the regularizer ensures learning the minimal x latents"; a source comment left by the authors reads "Better to have a more formal definition of minimal." The MI-to-KL step is exact only when posterior and prior are compatible.
- RePo (Zhu, Simchowitz, Gadipudi, Gupta; arXiv 2309.00082). Read: the objective lines of the method section. max I(z_{1:T}; r_{1:T} | a_{1:T}) subject to I(z_{1:T}; o_{1:T} | a_{1:T}) < eps, relaxed to reward log-likelihood plus beta ( E sum_t KL( p(z_{t+1} | z_t, a_t, x_{t+1}) || q(z_{t+1} | z_t, a_t) ) - eps ) with beta set by dual ascent. No decoder. "in order to reduce extraneous information in the latents z_t about observations o_t, it is enough to match the latent posterior ... to our latent prior". Needs reward (it is what stops collapse). Recurrent, learned variances. An upper bound and an argument, no theorem on what the optimum keeps.
- PI-SAC (Lee, Fischer, Liu, Guo, Lee, Canny, Guadarrama; arXiv 2007.12401). Read: the sections defining the objective, the compression paragraph, the architecture lines. Conditional entropy bottleneck: min beta I(X; Z | Y) - I(Y; Z), bounded by E[ beta log ( e(z | x) / b(z | y) ) - log ( b(z | y) / (1/K) sum_k b(z | y^k) ) ], with X the past (and future actions) and Y the future (and rewards). The encoders are Gaussians with fixed variance: "Each MLP outputs 50-d mean followed by Batch Normalization for a multivariate Gaussian distribution, and we fix diagonal covariance at 1.0". The backward encoder's convolutional weights are an EMA. "Compression increases as beta goes from 0 to 1"; default beta = 0.01; "overly strong compression can be harmful". An auxiliary loss for a model-free agent, not a world model, but it is a fixed-variance stochastic encoder with a KL-type term to a second encoder and an InfoNCE whose critic is that fixed-variance Gaussian.
- InfoPower (Bharadhwaj, Babaeizadeh, Erhan, Levine; arXiv 2204.08585). Read: abstract and objective lines. Reconstruction-free. max sum_t I(O_t; Z_t) subject to sum_t ( - I(i_t; Z_t | Z_{t-1}, A_{t-1}) + I(A_{t-1}; Z_t | Z_{t-1}) + I(R_t; Z_t) ) >= c_0: contrastive I(O; Z) with a learned critic, the Dreamer-style KL to the transition prior, an inverse-dynamics ("empowerment") term and reward. Two theorems, about recovering controllable parts through the inverse-dynamics term.
- Dreaming (Okada, Taniguchi; arXiv 2007.14535). Read: the derivation and model-definition sections. Decoder-free Dreamer: J = sum_k ( J_NCE_k + J_KL_k ), learned bilinear critic, a separate linear dynamics for the contrastive term, random-crop augmentation, reward kept.
- DBC (Zhang, McAllister, Calandra, Gal, Levine; arXiv 2006.10742), TIA (Fu, Yang, Agrawal, Jaakkola; arXiv 2106.15612), Iso-Dream (Pan, Zhu, Wang, Yang; arXiv 2205.13817): keyword search of the sources only. DBC is reconstruction-free and uses reward (bisimulation distances). TIA and Iso-Dream reconstruct images and separate task or controllable content from the rest with reward or inverse dynamics. None is a bottleneck argument about observation noise.
- Alemi, "Variational Predictive Information Bottleneck" (arXiv 1910.10831): objective lines only. max I(theta; x_F) - (1 - beta) I(theta; x_P), about inference of parameters, relating beta to tempered Bayesian posteriors. Not a world model.
- Deep variational Bayes filters and the past-future information bottleneck paper were not opened.

### Identifiability results for LeJEPA-type models (bearing on claim (i))

- Klindt, LeCun, Balestriero, "When Does LeJEPA Learn a World Model?" (arXiv 2605.26379). Read: abstract, the setup section, the section on departures from the assumptions, limitations, the appendix on misspecified latent dimension. Observations are a deterministic function of the latent, x = g(z); there is no observation noise in the model. The encoder's output dimension equals the latent dimension "throughout".
- "On the Identifiability of Controlled World Models" (Zhang, Guan, and others; arXiv 2607.22430). Read: assumptions and theorem statements. Theorem 1 assumes "the observation map g is invertible", an encoder constrained to N(0, I_d), a deterministic predictor.
- DSReg (arXiv 2610.09457) and SplitJEPA (arXiv 2610.12349): abstracts only. Both build on LeJEPA's linear identifiability; neither abstract mentions observation noise.
So the JEPA identifiability results opened assume noise-free observations. None covers arbitrary observation noise. (Note E in this folder covers the three-measurement theorems.)

### Latent dimension (bearing on claim (ii))

- Dai and Wipf, "Diagnosing and Enhancing VAE Models" (arXiv 1903.05789). Read: the passage in the theory section. For a VAE with decoder and learnable decoder variance: "the VAE will naturally seek to produce perfect reconstructions using the fewest number of clean, low-noise latent dimensions ... For superfluous dimensions that are unnecessary for representing x, the associated encoder variance in these directions can be pushed to one." So surplus dimensions falling to the prior is published for VAEs. The mechanism there needs a decoder and a learned posterior variance.
- Klindt et al., appendix on misspecified latent dimension (true dimension N, encoder dimension M, SIGReg weight 1e-3). "On RealNVP the surplus dimensions collapse", the participation ratio of the embedding covariance "stays at N up to M = 16", and at M = 32 and 64 "some seeds lose a latent". "On the spiral the surplus dimensions are filled with nonlinear functions of z". Main text: "Which subspace is kept ... remains open." So under SIGReg as actually trained, surplus dimensions do not reliably become Gaussian; in one of two settings they collapsed without being designed to.
- LeWorldModel (Maes, Le Lidec, Scieur, LeCun, Balestriero; arXiv 2603.19312). Read: the objective lines and one appendix paragraph. L = L_pred + lambda SIGReg(Z) with lambda = 0.1, so SIGReg is a weighted penalty in practice, not a hard constraint. "performance drops when the embedding dimension falls below a certain threshold (around 184), while increasing the dimension beyond this value yields diminishing returns and leads to performance saturation."
- Sub-JEPA (arXiv 2605.09241). Read: abstract, introduction, loss line. "enforcing an isotropic Gaussian prior directly in this ambient space introduces an overly strong bias"; "the full-space Gaussian prior in LeWM forces the latent space into unnecessarily high rank". Remedy: apply the Gaussian regulariser in several fixed random low-dimensional projections.
- UR-JEPA (arXiv 2606.01443), abstract only: the isotropic Gaussian target "is in tension with the manifold hypothesis"; the remedy is a target measure with a stated intrinsic dimension n. "LeJEPA Features Are Not Isotropic, and Should Not Be" (arXiv 2611.31216), abstract only: SIGReg "in practice, cannot achieve its goal" and "the isotropic Gaussian target is too strict".
So the criticism that SIGReg's full-dimension Gaussian target does not fit a latent larger than the content is published three times in 2026, with remedies different from ours. None of them trades the regulariser against a likelihood with a noise floor.

### Other decoder-free world models found

- "Contrastive World Models" (arXiv 2609.22175; loss lines only, covered in note D): Dreamer with a Deep InfoMax InfoNCE in place of the decoder, KL to the transition prior and reward kept.
- R2-Dreamer (arXiv 2603.18202) and Dreamer-CDP (arXiv 2603.07083): abstracts and loss lines. Decoder-free DreamerV3 variants (Barlow Twins term; cosine prediction with stop-gradient). Both keep the KL terms with free bits, a recurrent state and reward.

## What of our method is already published, what was not found

Published, with the paper.

- A sequential ELBO in which the image log-likelihood is replaced by a mutual-information term and the KL to a learned transition prior is kept: Dreamer v1 (2019), CVRL (2020), Dreaming (2020), InfoPower (2022). Without any reward in the world-model loss: Contrastive Active Inference (2021).
- The derivation of that objective from an information bottleneck with a coefficient beta on the KL: Dreamer v1, Appendix B.
- A per-frame encoding with Gaussian noise of fixed variance added, and the explanation that the fixed noise bounds the NLL and lets a contrastive term set the scale: PC3 (2020). Fixed-variance stochastic encoders also in PI-SAC (2020) and the nonlinear information bottleneck (2017).
- NLL of the noisy next latent under a learned transition, alongside a contrastive term: PC3 (fixed transition variance), TPC (learned transition variance).
- NLL of a sampled target embedding under a predictor with learned variance, with no decoder: VJEPA (2026).
- Entropy estimator (A), InfoNCE with the known posterior as critic and no learned critic: Poole et al. (2019) in general; TPC's static term in the fixed-variance Gaussian form; the pairwise form in the nonlinear information bottleneck.
- The variant with the transition prior as critic: PC3 and TPC.
- Entropy estimator (B), the log-determinant with a fixed noise floor: CorInfoMax (2022), the coding rate of MCR^2 (2020), the LogDet estimator of Shwartz-Ziv et al. (2023).
- With a fixed-noise encoder, mutual information equals entropy of the noisy latent minus a constant, and the free energy is "KL to the transition prior minus that entropy": Arnez and Gomez-Villa (2026), as a reading of LeJEPA.
- A KL of the per-frame posterior to N(0, I) added to a latent NLL: VJEPA.
- The identity that the mutual information minus the per-sample KL to N(0, I) is minus the KL of the aggregate posterior to N(0, I): InfoVAE (2017); Var-JEPA and JEDI (2026) for JEPAs, both linking the aggregate term to SIGReg.
- A raised weight on the KL to the transition prior as the way to remove irrelevant content: Denoised MDPs (weight 1 + c on the signal latent's KL; decoder, reward), RePo (weight set by dual ascent, its values were not checked; no decoder, reward).
- Surplus latent dimensions falling to the prior: Dai and Wipf (2019) for VAEs with a decoder. The criticism of SIGReg for latents larger than the content: Sub-JEPA, UR-JEPA, arXiv 2611.31216.

Not found in any opened paper.

- The complete loss beta NLL_theta(s_t | s_{t-1}, a_{t-1}) - h(s_t) + 0.5 ||m_t||^2 for a pixel world model with no decoder, no reward, no EMA and no stop-gradient. The two nearest are TPC (has the NLL and estimator (A), lacks the scale term, adds a temporal contrastive term, reward and recurrence) and VJEPA (has the NLL and the scale term, lacks the entropy term, needs EMA).
- The entropy of the noisy latent actually estimated and optimised with weight 1 against beta times a learned-variance NLL. Arnez and Gomez-Villa write the functional but do not estimate the entropy, and say they have no beta-weighted trade-off.
- A theorem that for beta above 1 the optimal latent is independent of observation noise given the state, under observation noise that need not be additive or Gaussian. The nearest statements are weaker or about other objectives: VJEPA's Proposition 1 (discarding a nuisance costs nothing), TPC's Lemma 1 and the remark after it (what a temporally predictive encoder discards is irrelevant to control; under a capacity limit it "will favor" predictable information), Denoised MDPs (minimality asserted, with a decoder), RePo (an upper bound). The JEPA identifiability theorems opened assume no observation noise.
- The claim that what is kept does not depend on the latent dimension, with the mechanism that a dimension with nothing predictable falls below the fixed noise. The mechanism's ingredients exist (a noise floor in PC3, CorInfoMax and the coding rate; pruning of surplus dimensions in VAEs), but no opened paper makes the claim for a decoder-free predictive model or tests it.
- beta = 1.1, or any NLL or KL weight above the weight of the spreading term, in a decoder-free model.

Four cautions from the published record. These are readings of what the papers report, not measurements on our model.

- Weights. TPC uses 0.1 on the NLL against 1 on each contrastive term and reports collapse for larger values; PC3 uses 1 against 1 after searching up to 1 only; PI-SAC's default compression weight is 0.01 and "overly strong compression can be harmful"; VJEPA uses 0.01 and reports collapse when the regulariser is strong. None has our scale term or our exact estimator. A possible reason for the small weights, not tested here: TPC's and PC3's spreading terms are InfoNCE bounds, which cannot exceed the log of the batch size (Poole et al.), so their push saturates while the NLL's pull does not. If that is the reason, it applies to our estimator (A) as well and not to (B). Whether beta = 1.1 is stable is an open empirical question on which the nearest evidence points the other way.
- Estimator choice. On the argument of Arnez and Gomez-Villa, the log-determinant is an upper bound on the entropy and "unsafe" to maximise, while a pairwise or InfoNCE estimate is a lower bound and "safe". So the two cautions pull in opposite directions for (A) and (B).
- "Traded against the NLL instead of imposed as a constraint". In LeWorldModel SIGReg is already a penalty with weight 0.1, not a constraint; it is the theory papers (Klindt et al., Arnez and Gomez-Villa, arXiv 2607.22430) that model it as a satisfied constraint. The difference that survives is what is weighed: a normality test statistic on projections of noise-free embeddings, against a KL of the noise-smoothed marginal that has a floor at sigma.
- Performance precedent. In Dreamer v1 the contrastive variant loses to reconstruction on most tasks; in Var-JEPA the decoder-free variant with an aggregate Gaussian regulariser is 16 points below the full model on a synthetic probe. TPC and CVRL report the reverse on distractor backgrounds.

## Not verified

- Dreamer v1: whether the state model's variance is learned or fixed, and exactly which observations enter the sum over o' (the paper says "the current sequence batch"). The released code would settle both; it was not opened.
- CVRL: whether the code scales or clips the KL. The paper's equations have no coefficient; the "3 nats" figure comes from the TPC paper's description of its baseline.
- Arnez and Gomez-Villa: the appendix sections on autoregressive rollout, MPC and the expected-free-energy terms were not read line by line. The statement that the paper never writes the entropy-plus-cross-entropy identity rests on reading the main text and searching the file, not on reading every appendix line.
- VJEPA: Sections 5 and 6 and several appendices were not read. Publication at ICML 2026 is from a search result, not from the paper.
- PC3: the numerical value of the fixed transition variance, and whether "latent noise 0.1" is a standard deviation or a variance. (TPC writes N(0, 0.2^2) for its temporal term and "0.2 as the fixed variance" for its static term.)
- TPC: whether noise is added to the anchor encoding inside the static term, and whether the consistency term uses the noisy or the clean target.
- Hoffman and Johnson 2016 ("ELBO surgery") was not opened; the attribution is Var-JEPA's. LeJEPA itself (arXiv 2511.08544) was not re-read in this check; the description of SIGReg comes from the LeWorldModel and Arnez sources.
- Read at abstract level only: UR-JEPA (2606.01443), arXiv 2611.31216, DSReg (2610.09457), SplitJEPA (2610.12349), "Back to Parsimonious Latents" (2605.25620).
- Read only by keyword search of the source: DBC, TIA, Iso-Dream, Shwartz-Ziv et al. 2023, the MCR^2 rate formula, R2-Dreamer, Dreamer-CDP, Contrastive World Models.
- Named in search summaries and not opened: CoRe (arXiv 2112.01163), DreamingV2 (2203.00494), Dream to Generalize (2506.05419), SD-JEPA (2605.31111), arXiv 2609.04264 (on collapse avoidance being insufficient), LeWAM (2610.12407), IFactor (2306.06561), arXiv 2408.13498, arXiv 2603.14131 (a "TV-series" noise testbed; only a PDF is available and it was not read), DWMR (2603.01748).
- Not searched or not opened: deep variational Bayes filters, the past-future information bottleneck paper, Efroni et al. on exogenous noise, AC-State. No claim is made about them.
- A negative search result is not proof of absence. Ten queries were run; conference proceedings without arXiv versions and papers posted after late November 2026 could be missed.

Search queries used (6 December 2026):
1. decoder-free latent world model JEPA fixed-variance stochastic encoder KL to learned transition prior unused latent dimensions collapse to prior 2026 arXiv
2. variational JEPA world model "learned variance" predictor negative log-likelihood entropy regularizer no EMA no stop-gradient arXiv 2026
3. SIGReg LeJEPA overcomplete embedding dimension intrinsic dimension "KL" aggregate posterior Gaussian regularizer trade-off prediction loss anisotropic 2026
4. reconstruction-free world model "transition prior" KL "mutual information" between observation and latent "beta" greater than one removes observation noise theorem latent state identifiability 2025 2026 arXiv
5. JEPA world model log-determinant entropy regularizer "fixed noise" encoder Gaussian negative log-likelihood predictor learned variance "rate" unused dimensions "latent dimension" independent arXiv 2026
6. JEPA "minimal sufficient statistic" theorem observation noise "non-additive" latent predictive representation discards unpredictable noise proof 2026 arXiv
7. latent world model no decoder "stochastic encoder" "fixed variance" noise InfoNCE "transition" Gaussian critic entropy "collapse" "information bottleneck" predictable latent dimensions pruned "world model" arXiv 2025
8. "JEPA" theorem "noisy TV" OR "unpredictable noise" information bottleneck "beta" predictive latent "world model" encoder discards noise proof identifiability "observation noise" arXiv 2026
9. "world model" JEPA pixels "entropy" of latent marginal minus "negative log-likelihood" learned variance transition "noise" sigma fixed encoder "coding rate" OR "log det" OR "InfoNCE" no EMA no decoder "dimension" inactive arXiv 2026 variational LeWorldModel
10. "contrastive" "variational" recurrent state-space model InfoNCE replaces reconstruction KL transition prior "without reward" OR "reward-free" latent world model distractors 2022 2023 2024 arXiv "ELBO" "mutual information"
