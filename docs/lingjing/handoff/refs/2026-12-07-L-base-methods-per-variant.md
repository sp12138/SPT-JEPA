Date 2026-12-07. Produced by a background agent for the method-design session (direction `complete-state-redesign`). How facts were read: 42 web lookups (limit 45) and six local notes; every fact carries one mark. (read) = reported in this session by a fetch tool from the page named; the tool returns an extraction made by a small model, not the raw page, and covers at most the first 100,000 characters. (snippet) = from a search-result summary, page not opened. (note A), (note D), (note H), (note I), (note K) = carried from the note of that letter in this folder, which says how it was read. (memory) = not seen in this session; treat as a lead. (computed) = my arithmetic from read numbers. Sentences that begin "My reading" are judgments. Nothing was run.

# L. Base methods per variant: which published, released world model each arm could build on

The objective, for reference (handoff document `docs/lingjing/handoff/2026-12-06-arms-00-common-foundation-and-test-bench.md`, Section 5.2):

    J = R - beta * KL( q(s_t | x_t) || p_theta(s_t | C_t) )

In words: the representation s_t of one frame x_t should carry as much information about that frame as possible (the term R), and pays beta for every nat that the predictor p_theta could not forecast from the past frames and actions C_t. V1 computes R by a contrastive estimate, V2 by a log-determinant of the covariance, V3 by a pixel decoder that sees only the forecast. The handoff document names three conditions: T1 (each frame is encoded on its own), T2 (nothing computed from a frame reaches the forecast of that frame), T3 (beta above 1 for V1 and V2, above 0 for V3). They are used below to say what a base already satisfies.

"Base" below means: take the method's code and training pipeline, change its loss into J, train everything including the encoder, and compare with the unchanged method on its own benchmark.

## 1. Bottom line

1. Two released code trees between them hold a base for every variant, both under the MIT licence, both at a few GPU-hours per run. For planning toward goal images from offline data (the project's protocol): LeWorldModel, `lucas-maes/le-wm`, with the library stable-worldmodel. For reward-driven benchmarks: `NM512/r2dreamer` (PyTorch, ICLR 2026), where one switch selects DreamerV3 with its decoder, Dreamer with a contrastive term, DreamerPro, or R2-Dreamer.
2. V2, first choice: LeWorldModel. Its loss is squared forecast error plus 0.1 times a Gaussian regulariser, one frame per representation, no EMA, no stop-gradient, no reward. The conversion is three changes. Second: R2-Dreamer, which puts a covariance term where DreamerV3 has its decoder (DeepMind Control, Meta-World).
3. V1: no published contrastive world model meets all five conditions. Best available: (a) the LeWorldModel pipeline with a contrastive term in place of its regulariser, starting from the MIT fork `jackboyla/action-contrastive-jepa`; its own contrastive-forecast variant scored 62.5 on PushT against 93.2 for the unchanged base, so the published precedent is negative. (b) The contrastive option of `NM512/r2dreamer`, which is Dreamer's contrastive variant: J with beta = 1 and a posterior that reads the past. For the categorical form: TWISTER (Apache-2.0, Atari 100k mean 162).
4. V3, first choice: DreamerV3 (MIT). Its loss is the comparison variant V4 (decoder on the frame's own representation), and it has published numbers both on control with natural video backgrounds, where the earlier Dreamer fails, and on offline goal planning. Second: the transformer models STORM and TWISTER, where the representation is already computed from one frame and the decoder already sees only that representation, so the conversion is one change. STORM has no licence file; TWISTER is Apache-2.0.
5. A variant for which starting from the arm's own skeleton looks as good as any base: V1. The strong contrastive world models are either old (TPC, CVRL: TensorFlow code of 2020 and 2021) or keep a pixel decoder (TWISTER). My reading: run V1 inside the LeWorldModel pipeline, so that V1 and V2 differ only in R and share the base's reference row.
6. Released weights: LeWorldModel and its baselines have them. DreamerV3, R2-Dreamer, TWISTER, STORM, PLDM, RePo and Denoised MDP list none. Every run here costs hours, so starting from weights saves little.
7. Relatives that already weigh a KL to a learned prior: Denoised MDP (CC BY-NC 4.0, with decoder) and RePo (no licence file, no decoder, reward as the information term). Their value is the benchmark: control with noisy or distracting frames, which is where the theory's claim would show.
8. No code found for three of the named candidates: the image method JEM (arXiv 2610.10013), the content-geometry paper of Ren et al. (arXiv 2611.35007), and "Contrastive World Models" (arXiv 2609.22175). They can lend a loss term, not a pipeline.
9. Unfreezing a frozen-encoder model (DINO-WM, the small JEPA-WMs models) is affordable but weak as a base: no published number with the encoder trained, and the representation is a grid of 196 tokens.
10. Evidence against the plan, as found: every decoder-free base charges the encoder for the KL at weight 0.1 or less, with one nat free; DreamerV3 with the decoder simply removed is listed as a failing ablation; PushT is the task where no published alternative has beaten the LeWorldModel base.

## 2. Two code trees that hold several bases

**LeWorldModel pipeline.** `https://github.com/lucas-maes/le-wm`, MIT; checkpoints for PushT, Cube, TwoRooms and Reacher on Hugging Face; baseline checkpoints (PLDM, DINO-WM and others) on Google Drive (note I). Library `galilai-group/stable-worldmodel`, MIT: implements DINO-WM, PLDM and LeWorldModel, planners (CEM, MPPI, gradient), over 30 environments (note I). A second paper on the library appeared on 20 May 2026 (arXiv 2605.21800); its abstract names no baselines or numbers (read). The fork `https://github.com/jackboyla/action-contrastive-jepa` (MIT under the upstream copyright) adds three other anti-collapse terms as configurations and a five-task table with three seeds (read).

**r2dreamer.** `https://github.com/NM512/r2dreamer`, MIT, PyTorch, 207 stars (read). Described as "an efficient PyTorch DreamerV3 reproduction" (read). The option `model.rep_loss` takes `r2dreamer`, `dreamer`, `infonce` or `dreamerpro` (read). Benchmarks wired in: DeepMind Control from pixels and from states, Meta-World, DMC-Subtle (control tasks with tiny task-relevant objects), Atari 100k, Crafter, Memory Maze, IsaacLab (read). Time for 1 million environment steps of Walker Walk on one RTX 3080 Ti: R2-Dreamer 4.4 hours, Dreamer 7.0, DreamerPro 10.4, the DreamerV3 author's JAX code 6.6 (read, R2-Dreamer paper Table 1). No checkpoints on the page (read).

My reading: with these two trees, each arm's base and its unchanged reference row come from the same code, on one protocol the project owns (goal images, offline, no reward) and one the model-based reinforcement-learning community reads (reward-driven).

## 3. Shortlists per variant

### 3.1 V2 (variance-based information term, no pixel decoder)

#### V2, rank 1: LeWorldModel (LeWM, arXiv 2603.19312)

- What it is. A world model of about 15 million parameters trained end to end from pixels with two loss terms, then used by search (the cross-entropy method, CEM) toward the encoding of a goal image (note A). It is the reference that the 2026 papers on JEPA world models compare against: notes A and D list more than ten follow-ups on its tasks.
- Code and licence. `lucas-maes/le-wm`, MIT (note I).
- Weights. Released for PushT, Cube, TwoRooms, Reacher (note I).
- Benchmarks and numbers. Planning success in percent. Own paper, PushT, three seeds, 50 trajectories: LeWorldModel 96.0 ± 2.83, DINO-WM 92.0 ± 1.63, PLDM 78.0 ± 5.0 (read, its Table 5); TwoRoom 87 (note D). Its numbers for TwoRoom, Reacher and Cube were not in the text the tool returned. Re-runs by others under matched protocols: 85.5 TwoRoom, 68.8 Reacher, 93.2 PushT, 66.2 Cube, 58.0 Scene, three seeds (read on the fork's page; note D); 97.4, 96.0, 83.6, 68.0 on the first four in the Progress-JEPA paper (note D); the official checkpoint at 82.0 on PushT in a paired test of another paper (snippet). The base's number moves by 10 points and more between papers, so only a matched table counts (note D).
- Cost. "a single GPU in a few hours"; 10 epochs, batch 128, sub-trajectories of 4 frames; 10,000 to 20,000 episodes per task (read). The fork trains on one A100 with 40 GB by default (read).
- Its loss in the notation of J.

      L = || shat_{t+1} - e(x_{t+1}) ||^2  +  0.1 * SIGReg(Z)

  In words: squared error between the forecast and the next frame's embedding, plus a regulariser that pushes the batch of embeddings toward an isotropic Gaussian along 1,024 random directions (read). The squared error has the place of the KL: it is the KL to a Gaussian predictor of fixed variance when the encoder has no noise (note H, Section 3). SIGReg has the place of R: it is a term on the spread of the representations. An effective beta cannot be read off, because SIGReg is a test statistic and not an entropy in nats (note H).
  - One frame per representation: yes. A ViT-tiny reads one frame; the class token goes through a one-layer projector with batch normalisation to 192 numbers (read). T1 holds.
  - EMA: no. Stop-gradient: no. Quote: "We do not employ stop-gradient, exponential moving averages, or additional stabilization heuristics." (read). Augmentation: none found (read). Reward: none; actions are inputs of the predictor (note I).
- Conversion.
  1. Add Gaussian noise of fixed standard deviation to the encoder output (the posterior q).
  2. Let the predictor output a mean and a variance, and replace the squared error by beta times the KL of the noisy representation to that forecast, with beta above 1.
  3. Replace SIGReg by 0.5 logdet(I + Cov(m) / SIGMA^2).
  4. Check the batch normalisation in the projector. If it is the last operation, it fixes the variance of every dimension at 1, which Section 5.7 of the handoff document calls a floor of unlimited weight. Move it, remove it, or keep it and report it as a technique of the base.
  The planner and its cost (distance between encodings) stay.
- Start from released weights: possible, but a run costs hours, and the released weights were trained with the regulariser's scale, so SIGMA would have to be set against that scale.
- Main risk. PushT: every published alternative to this base is equal or worse there (86.7, 62.5, 69.0, 90.8 against 93.2, 93.2, 86.0, 91.2; note D). Gains by others came on TwoRoom, Cube and Scene (note D). The embedding size matters in the base (performance falls below about 184 dimensions; note H), and its predictor needs dropout 0.1 (78 against 96 on PushT without it; note A).

#### V2, rank 2: R2-Dreamer (arXiv 2603.18202, ICLR 2026)

- What it is. DreamerV3 with the pixel decoder removed and replaced by a redundancy-reduction term in the style of Barlow Twins (a self-supervised image method that makes the cross-correlation matrix of two embeddings close to the identity), with no augmentation (read). The policy is an actor and critic trained on imagined rollouts, as in Dreamer.
- Code and licence. `NM512/r2dreamer`, MIT (read).
- Weights. None on the page (read).
- Benchmarks and numbers. DeepMind Control from pixels (20 tasks), Meta-World (50 tasks), DMC-Subtle (5 tasks); five seeds. The text says "competitive" with DreamerV3 and TD-MPC2 on the first two and a "substantial" gap on DMC-Subtle; the numbers are in figures only (read).
- Cost. 4.4 hours per 1 million steps on one RTX 3080 Ti (read). A sweep of 20 tasks and 5 seeds is about 440 GPU-hours of that card (computed).
- Its loss in the notation of J.

      L = 0.05 * L_BT  +  L_reward  +  L_continue  +  1.0 * max(1, KL[ sg(q) || p ])  +  0.1 * max(1, KL[ q || sg(p) ])
      L_BT = sum_i (1 - C_ii)^2 + 0.0005 * sum_{i != j} C_ij^2

  In words: C is the cross-correlation, over the batch, between the image embedding of frame t and a linear map of the model state of frame t (read). L_BT has the place of R: it rewards the state for carrying each direction of the frame's embedding once. It is a second-moment term, like the log-determinant of V2, but on a cross-correlation and not in nats. The two KL terms are the KL of J, split in two copies with a stop-gradient (sg) on one side each; the encoder is charged 0.1 per nat and the first nat is free (read).
  - One frame per representation: no. The posterior is q(z_t | h_t, e_t): it reads the recurrent state h_t, which summarises the past (read). T1 does not hold.
  - EMA: none in the world model. Stop-gradient: yes, in the KL split, and the image embedding is detached inside L_BT (read). Augmentation: none (read). Reward: yes (read).
- Conversion.
  1. Compute the posterior from the frame alone (T1), with fixed noise or with the base's categorical codes.
  2. Replace L_BT by the log-determinant term on the encoder output, with no detached side.
  3. Use one KL with one weight beta above 1 and no stop-gradient split; lower the one free nat to zero by the end of training, or justify it under Section 5.7.
  4. Keep the reward and continue heads and the actor-critic (uses reward; noted).
- Start from released weights: none exist.
- Main risk. The conversion touches the model, not only the loss (step 1). The paper lists "Dreamer without Decoder" among its ablations as a failing variant (read; numbers in figures), so the information term carries the whole representation. The standard benchmarks carry little frame-specific noise; DMC-Subtle and the natural-background tasks of Section 3.4 are where a difference could show.

#### V2, rank 3: PLDM (arXiv 2502.14819, NeurIPS 2025 poster per a search listing)

- What it is. A JEPA world model trained end to end from pixels on offline data without reward, kept from collapsing by variance and covariance terms in the style of VICReg, plus a time-similarity term and an inverse-dynamics term; it plans with a sampling planner (note A; snippet).
- Code and licence. `https://github.com/vladisai/PLDM`, MIT, 84 stars, 5 commits (read). Also implemented in stable-worldmodel (note I).
- Weights. None on its page (read); a PLDM baseline checkpoint is among the LeWorldModel baselines on Google Drive (note I).
- Benchmarks and numbers. 23 navigation datasets. Two-Rooms 98.0 percent; without the variance term 13.4, without the covariance term 29.2, without time-similarity 71.0, without inverse dynamics 98.0 (note A). In the LeWorldModel paper it is the weaker baseline on PushT (LeWorldModel "18% higher") and the stronger on Two-Room (read).
- Cost. Not on its page (read).
- Its loss in the notation of J. Squared forecast error (the place of the KL), a floor on the standard deviation of each dimension and a penalty on covariances (the place of R), a slowness term, and an action-prediction term. The LeWorldModel paper counts seven terms and six weights, and calls its training curves "noisy and non-monotonic" (read). One frame per representation; no EMA; no reward (note A).
- Conversion.
  1. Noise on the encoder output and the KL with a predicted variance, in place of the squared error.
  2. One log-determinant term in place of the variance and covariance terms.
  3. Drop the time-similarity and inverse-dynamics terms, or keep one as a technique of the base with a justification (the inverse-dynamics term is an action-prediction loss).
- Start from released weights: not practical.
- Main risk. Navigation only; the base is known to be hard to tune; LeWorldModel already claims the story "six weights reduced to one".

#### V2, rank 4: the content-geometry model of Ren et al. (arXiv 2611.35007)

- What it is. A comparison of anti-collapse terms for end-to-end JEPA world models, and two regularisers: a one-sided floor on the variance along random directions (SVReg), and the same with a slowness term and a gated residual predictor (Slow SVReg) (note A).
- Code. No link on the arXiv abstract page; the comments field says only "34 pages" (read). One search found no repository (snippet).
- Benchmarks and numbers. Planning success, stop-gradient / SVReg / Slow SVReg: U-maze with hard goals 65.0 / 96.4 / 98.7, Cube 80.4 / 76.9 / 89.1, PushT 44.0 / 75.0 / 87.3 (note A).
- My reading. Without code it cannot be a base in the sense asked. It stays what the handoff document already makes it: a row re-implemented in the bench (`vfloor`), and the paper whose protocol the lead reads.

### 3.2 V1 (contrastive information term, no pixel decoder; and its categorical form)

#### V1, rank 1: the LeWorldModel pipeline with a contrastive term (fork `jackboyla/action-contrastive-jepa`, arXiv 2608.17542)

- What it is. The fork takes LeWorldModel, removes its Gaussian regulariser and prevents collapse by a contrastive loss. Its main method contrasts actions (it picks the action taken out of the batch's actions); a second configuration, `lewm_accpc`, picks the true next representation out of the batch (note D; read).
- Code and licence. `https://github.com/jackboyla/action-contrastive-jepa`, MIT under the upstream copyright; configurations `lewm` (base), `lewm_masked`, `lewm_masked_action_nce`, `lewm_accpc` (read).
- Weights. The base's weights from the upstream collection; none of its own on the page (read).
- Benchmarks and numbers. Same five tasks, three seeds. Base / contrast over actions: TwoRoom 85.5 / 90.7, Reacher 68.8 / 68.3, PushT 93.2 / 86.7, Cube 66.2 / 78.8, Scene 58.0 / 80.0 (read). The contrastive-forecast configuration has one published number: 62.5 on PushT (note D); none on the page (read).
- Cost. About 15 million parameters, one GPU, 10 epochs (read).
- Its loss in the notation of J. The contrastive-forecast configuration is squared forecast error plus an InfoNCE that asks the forecast to identify the true next representation among the batch; representations lie on the unit sphere; the paper gives no formula (note D). In J's terms this InfoNCE estimates the information shared by the forecast and the frame's representation, not I(x_t; s_t); there is no posterior noise and no KL with a weight. T1 holds as in the base. No EMA, no stop-gradient, no reward (note D).
- Conversion.
  1. Add fixed Gaussian noise to the encoder output.
  2. Information term on the frame's own representation: InfoNCE with the posterior as critic, logits -||s_i - m_j||^2 / (2 SIGMA^2) (published as an estimator by Poole et al. and used as TPC's static term; note H).
  3. Forecast term: beta times the KL to a predictor with mean and variance, beta above 1, in place of the squared error and of the contrastive forecast.
  4. Decide on the unit-sphere normalisation: Section 5.7 of the handoff document allows a fixed length per representation.
- Start from released weights: the base's, with the caveat of V2 rank 1.
- Main risk. The one published contrastive forecast in this pipeline is 31 points below the base on PushT, and the paper does not explain it (note D). An InfoNCE estimate cannot exceed the log of the batch size, which the nearest published models answer with a small weight on the forecast term (note H).

#### V1, rank 2: Dreamer with a contrastive term, inside `NM512/r2dreamer`

- What it is. Dreamer's contrastive variant (2019): the pixel decoder is replaced by a term that makes each state identify its own frame among the frames of the batch, and the KL to the transition prior and the reward head are kept (note H). The R2-Dreamer paper runs it on the DreamerV3 code as the baseline "Dreamer-InfoNCE" (read).
- Code and licence. `NM512/r2dreamer`, option `model.rep_loss=infonce`, MIT (read).
- Weights. None (read).
- Benchmarks and numbers. A baseline in R2-Dreamer's figures on DeepMind Control, Meta-World and DMC-Subtle; no numbers in the text (read). In the 2019 paper the contrastive variant "solves about half of the tasks" and loses to reconstruction on most (note H).
- Cost. Not stated for this option; the neighbouring options take 4.4 to 10.4 hours per 1 million steps on one RTX 3080 Ti (read).
- Its loss in the notation of J. As published in 2019:

      J_S^t = ln q(s_t | o_t) - ln sum_{o'} q(s_t | o')        (information term, a learned critic)
      J_D^t = - beta KL( posterior || transition prior )        (beta = 1, 3 nats free in 2019)

  In words: this is J with R an InfoNCE estimate of I(x_t; s_t) and beta = 1 (note H). Differences from V1: the posterior reads the past (T1 does not hold), the critic is a separate network, the reward head is part of the model.
- Conversion.
  1. Posterior from the frame alone, with fixed noise (T1).
  2. The posterior itself as the critic, so the separate critic network goes.
  3. One KL with beta above 1; no stop-gradient split; free nats lowered to zero by the end.
  4. Keep the reward head and the actor-critic (noted).
- Start from released weights: none exist.
- Main risk. The base is a weak baseline, so a gain over it is likely but proves less; the bar that matters in the same figures is DreamerV3 and R2-Dreamer. The formula and weights of this option in the PyTorch code were not read.

#### V1, rank 3, for the categorical form: TWISTER (arXiv 2503.04416; ICLR 2025 (memory))

- What it is. A transformer world model with categorical representations that adds to a STORM-like model a contrastive term predicting future representations several steps ahead given the actions (read). It reports the highest Atari 100k score among methods without search at the time (read).
- Code and licence. `https://github.com/burchim/TWISTER`, Apache-2.0 (read).
- Weights. None on the page (read).
- Benchmarks and numbers. Atari 100k, 26 games, 5 seeds, human-normalised mean / median in percent: TWISTER 162 / 77; without the contrastive term 112 / 44; without augmentation 120 / 68. In its table: STORM 127 / 58, DreamerV3 112 / 49, Delta-IRIS 139 / 53, IRIS 105 / 29, TWM 96 / 51 (read). DeepMind Control is also supported (read).
- Cost. Not found in the paper or on the page (read). STORM, which has the same structure, takes 4.3 hours per game on one RTX 3090 (read).
- Its loss in the notation of J.

      L = L_rec + L_reward + L_continue + 0.5 * max(1, KL[ sg(q) || p ]) + 0.1 * max(1, KL[ q || sg(p) ]) + L_cpc

  In words: the representation is 32 categorical codes of 32 classes, drawn from q(z_t | o_t), which reads the single current frame (read). T1 holds in the base. The decoder is fed z_t only (read). L_cpc is an InfoNCE over 10 future steps with the rest of the batch as negatives and random crops of the contrastive samples (read). R is the reconstruction of the frame from its own codes (the V4 term) plus a temporal contrastive term; the encoder is charged 0.1 per nat with one nat free. No EMA in the world model. Reward: yes (read).
- Conversion to the categorical form of V1.
  1. Remove the decoder and L_rec.
  2. Information term in closed form for categorical codes: for each code, the entropy of the batch-mean distribution minus the mean entropy of each frame's distribution (the term of the image method JEM; note K).
  3. One KL between categorical distributions, beta above 1, no stop-gradient split, no free nat at the end.
  4. Switch the temporal contrastive term and its augmentation off, or keep it as a technique of the base with a justification.
  5. Keep reward and continue heads (noted).
- Start from released weights: none exist.
- Main risk. Removing the decoder is a large change on Atari, where small visual details decide scores (the DIAMOND repository's subtitle is "Visual Details Matter in Atari"; read). Atari frames carry little frame-specific noise, so the theory predicts no gain there. The sum over 32 codes counts shared content more than once (note K). JEM itself has no released code (note K; snippet), so its term would be re-implemented.

#### V1, rank 4: DreamerPro (arXiv 2110.14565; ICML 2022 (memory))

- What it is. Dreamer with the decoder replaced by prototypes: each frame is softly assigned to one of 2,500 learned cluster centres, and the model state must predict that assignment (read). It is the working reconstruction-free Dreamer on natural-background control.
- Code and licence. `https://github.com/fdeng18/dreamer-pro`, MIT, TensorFlow 2, built on the DreamerV2 code; it also contains a re-implementation of TPC (read). A PyTorch version is the option `dreamerpro` of `NM512/r2dreamer` (read).
- Weights. None (read).
- Benchmarks and numbers. Six DeepMind Control tasks, 1 million steps, 3 seeds. Mean NDB, the paper's distance-to-best score, lower is better (expansion of the abbreviation not confirmed): standard tasks Dreamer 0.101, TPC 0.284, DreamerPro 0.002; natural video backgrounds Dreamer 0.890, TPC 0.222, DreamerPro 0.036. Returns with natural backgrounds, Dreamer / TPC / DreamerPro: Finger Spin 10 / 655 / 826, Walker Run 35 / 161 / 394 (read).
- Cost. 10.4 hours per 1 million steps on one RTX 3080 Ti in the PyTorch version (read).
- Its loss in the notation of J. J_SwAV + J_Temp + J_R - J_KL, all weights 1 (read). The assignment of a frame to prototypes is a categorical code with K = 2,500; the targets are equalised over the batch by the Sinkhorn-Knopp procedure, which has the place of "entropy of the mean code distribution"; the cross-entropy between target and prediction has the place of an alignment term (my reading, the same as note K's reading of JEM). It needs a momentum (EMA) encoder with update fraction 0.05 and random-shift augmentation; the posterior reads the past; reward is used (read).
- Conversion: the EMA encoder and the augmentation go, the next frame becomes the second view, the posterior is computed per frame, one KL with beta above 1. That is most of the method.
- Main risk. The conversion is not a short list. Its use is as a reference row on natural backgrounds.

### 3.3 V3 (pixel decoder that sees only the forecast)

#### V3, rank 1: DreamerV3 (arXiv 2301.04104)

- What it is. The standard reconstruction-based world model for reinforcement learning: a recurrent state-space model with categorical representations, a pixel decoder, reward and continue heads, and an actor and critic trained on imagined rollouts (read).
- Code and licence. `https://github.com/danijar/dreamerv3`, MIT, JAX, 4.1k stars (read). PyTorch reproduction: option `dreamer` of `NM512/r2dreamer`, MIT (read).
- Weights. None (read).
- Benchmarks and numbers. Atari 100k human-normalised mean 112, median 49, as quoted in TWISTER's table (read). Offline, with reward removed, planning toward goals, in DINO-WM's Table 1: Maze 1.00, Wall 1.00, Reach 0.64, PushT 0.30, against DINO-WM 0.98, 0.96, 0.92, 0.90 (read); the baselines there were not matched in tuning (note A). One 2026 diagnostic paper runs it on PushT, TwoRoom, Reacher and Cube beside JEPA models (note A). With natural video backgrounds the earlier Dreamer scores near zero (see DreamerPro above; read).
- Cost. "All Dreamer agents are trained on a single Nvidia A100 GPU each"; 400,000 frames for Atari 100k, 1 million steps for visual control (read). 6.6 to 7.0 hours per 1 million steps of Walker Walk on one RTX 3080 Ti (read). GPU-days per benchmark were not in the page read.
- Its loss in the notation of J.

      L = - ln p(x_t | z_t, h_t) - ln p(r_t | z_t, h_t) - ln p(c_t | z_t, h_t)
          + 1.0 * max(1, KL[ sg(q(z_t | h_t, x_t)) || p(z_t | h_t) ])  +  0.1 * max(1, KL[ q(z_t | h_t, x_t) || sg(p(z_t | h_t)) ])

  In words: R is the log-likelihood of the frame under a decoder that is given the frame's own representation z_t together with the recurrent state h_t. That is V4, the comparison variant. The KL is the KL of J; the encoder is charged 0.1 per nat and the predictor 1, each with one nat free (read).
  - One frame per representation: no, the posterior reads h_t (read). EMA: none in the world model (memory). Stop-gradient: in the KL split (read). Augmentation: none (memory). Reward: yes (read).
- Conversion.
  1. Posterior from the frame alone: q(z_t | x_t) (T1).
  2. Decoder input: h_t and a sample of the forecast p(z_t | h_t), in place of the posterior's sample (T2). h_t is already computed from earlier frames and actions only.
  3. One KL with one weight beta above 0, no stop-gradient split; the free nat lowered to zero by the end or justified.
  4. Keep reward and continue heads and the actor-critic (noted).
  The unchanged model is the V4 row.
- Start from released weights: none exist.
- Main risk. Two changes to the model before the loss changes. A decoder that sees only a forecast gives the encoder no gradient from the pixels of its own frame; the encoder then learns through the KL and through later forecasts only (my reading). On the standard tasks, with little frame-specific noise, the theory predicts parity at best; the claim needs the noisy-frame benchmarks of Section 3.4.

#### V3, rank 2: STORM (arXiv 2310.09615; NeurIPS 2023 (memory)) and TWISTER with its contrastive term off

- What it is. STORM is a transformer world model with categorical representations and a pixel decoder for Atari 100k; the representation of a frame comes from that frame alone and the decoder sees nothing else (read). TWISTER has the same structure and losses plus a contrastive term (Section 3.2).
- Code and licence. STORM: `https://github.com/weipu-zhang/STORM`, no licence file, 142 stars, "This project is no longer maintained" (read). TWISTER: `burchim/TWISTER`, Apache-2.0 (read).
- Weights. None for either (read).
- Benchmarks and numbers. Atari 100k, 26 games, 5 seeds: STORM mean 126.7, median 58.4 (read). TWISTER without its contrastive term: 112 / 44 (read).
- Cost. STORM: 4.3 hours per game on one RTX 3090 (read). 26 games and 5 seeds are about 560 GPU-hours of that card (computed).
- Its loss in the notation of J (STORM).

      L = || ohat_t - o_t ||_2 + L_reward + L_continue + 0.5 * max(1, KL[ sg(q(z_{t+1} | o_{t+1})) || p(z_{t+1} | h_t) ]) + 0.1 * max(1, KL[ q(z_{t+1} | o_{t+1}) || sg(p(z_{t+1} | h_t)) ])

  In words: z_t is drawn from q(z_t | o_t), 32 codes of 32 classes; the decoder computes ohat_t from z_t alone; the transformer state h_t forecasts the next codes (read). T1 holds. This is V4 with the encoder charged 0.1 per nat. No EMA and no augmentation in the world model; reward yes (read).
- Conversion.
  1. Decoder input: a sample of the forecast of frame t made from earlier frames, in place of the frame's own codes (T2). This is the only change to the model.
  2. One KL with one weight beta above 0, no stop-gradient split, the floor of one nat lowered to zero by the end or justified.
  3. For TWISTER as the code tree: the contrastive term and its augmentation off.
- Start from released weights: none exist.
- Main risk. STORM's code has no licence, which by default reserves all rights: private research use is common practice, but a modified copy could not be published. The licensed route is TWISTER's tree; whether its contrastive term can be switched off by configuration was not checked. A second licensed relative is TWM (`https://github.com/jrobine/twm`, MIT, PyTorch, ICLR 2023, marked "Currently WIP"; read), an earlier transformer world model with per-frame categorical codes (memory) at Atari 100k 96 / 51 (read in TWISTER's table). Atari has little frame-specific noise.

#### V3, rank 3: Denoised MDP (arXiv 2206.15477), as a reference row and a benchmark more than a base

- What it is. A Dreamer-style model with a decoder whose representation is split into a part that is controllable and relevant to reward and two parts for the rest, with a larger KL weight on the first part (note H).
- Code and licence. `https://github.com/facebookresearch/denoised_mdp`, CC BY-NC 4.0, PyTorch; tested on RTX Titan, 2080Ti, Titan XP; no checkpoints (read).
- Benchmarks. DeepMind Control (cheetah run, walker walk, reacher easy) in four versions: noiseless, video background, noisy sensor, camera jitter; and RoboDesk with distractors; 1 million steps per run. No numbers on the page (read).
- Its loss in the notation of J. L_recon + alpha (L_KL-x + beta L_KL-y + beta L_KL-z), alpha in {1, 2}, beta at most 1 (note H): reconstruction from the frame's own representation, and a raised price on the KL of the part meant to hold the signal.
- My reading. Converting it is not shorter than converting DreamerV3. Its use: its four noise versions are a published benchmark where reconstruction-based models are known to suffer, and it is the published method that already raises the KL weight to remove noise.

#### V3 on the project's own protocol (goal images, offline): no released base, two published reference rows

No reconstruction-based model with released code was found for the LeWorldModel tasks. Two published rows show what a decoder on the frame's own representation does there. LeWorldModel with a decoder loss added: PushT 86.0 ± 7.54 against 96.0 ± 2.83 without (read, its Table 7). DINO-WM with the decoder loss passed into the predictor: PushT 0.80 against 0.92 (read). My reading: on this protocol the V3 arm adds a decoder on the forecast to the LeWorldModel pipeline, and the row "decoder on the frame's own representation" is its V4 comparison with a published number. Whether the code of that ablation is in the repository was not checked.

### 3.4 Relatives with a weighted KL to a learned prior, and where frame-specific noise is benchmarked

| Method | Code and licence | What a conversion would be |
|---|---|---|
| RePo (arXiv 2309.00082): no decoder; reward log-likelihood plus beta times (KL of posterior to transition prior minus a budget), beta set by dual ascent (note H) | `https://github.com/zchuning/repo`, PyTorch, no licence file; also contains Dreamer, TIA, DBC and DeepMDP; distracted DeepMind Control (driving videos from Kinetics 400) and three ManiSkill tasks with Matterport backgrounds; no numbers, hardware or checkpoints on the page (read) | The information term R in place of reward as what keeps the representation from collapsing; posterior per frame; beta fixed above 1 or a dual ascent that ends there. Nearest relative of V1 and V2 |
| Denoised MDP | Section 3.3, rank 3 | Nearest relative of V3 and V4 |
| TIA (arXiv 2106.15612): reconstructs frames and separates task content from distractors with reward (note H) | An implementation is inside RePo's repository (read); the original repository was not opened | Not a short list: two models and a reward-based split |
| Robust Predictable Control (arXiv 2109.03214, NeurIPS 2021 spotlight) | Code said to be on the project page `ben-eysenbach.github.io/rpc` (snippet); not opened | It compresses what the policy reads, with a bit-rate limit (memory); not a world-model benchmark |
| PI-SAC, Dreaming, InfoPower, Contrastive Active Inference | Described in note H; code not checked | Auxiliary losses or small tasks; not bases |

Benchmarks with frame-specific noise that already have published numbers and released environment code: natural-background DeepMind Control (TPC, MIT; DreamerPro, MIT), the four noise versions of Denoised MDP (CC BY-NC 4.0), distracted DeepMind Control and ManiSkill of RePo (no licence file), DMC-Subtle of R2-Dreamer (MIT) (all read). My reading: for the reward-driven track, the clean demonstration is DreamerV3 (V4), its V3 conversion and the V1 and V2 arms in the `r2dreamer` tree, on standard tasks and on one of these noise benchmarks.

### 3.5 Bases that start from pretrained weights and are then trained end to end

- DINO-WM. Code MIT (note I). Frozen DINOv2 features, 196 patch tokens of 384 numbers per frame; predictor of about 19 million parameters; 100 epochs at batch 32; training hardware not stated; "The observation model remains frozen during training and testing"; no experiment with the encoder trained (read). Published numbers: PushT 0.90 (read).
- JEPA-WMs, small models. Licence CC BY-NC 4.0 (note I). A ViT-S encoder and a predictor of depth 6 for the simulated tasks; squared error on frozen features; the paper says such models "are not restricted to frozen encoders" and cites PLDM and EB-JEPA for joint training, but no experiment with the encoder trained was found in the part read (read). Best model against DINO-WM: PushT 70.2 against 66.0, Wall 78.8 against 64.1, Meta-World reach 58.2 against 44.8 (read). Training compute is in an appendix that was not read.
- Is unfreezing realistic? In compute, yes: the small DINOv2 encoder has about 22 million parameters (memory), and a run at these batch sizes fits one H200-class GPU. As a base, weak, for three reasons (my reading). First, there is no published number with the encoder trained, so the reference row would be the frozen recipe, and the comparison would mix the effect of unfreezing with the effect of the loss. Second, the unfrozen model with its own loss, squared error alone, has nothing against collapse, which is the reason LeWorldModel and PLDM carry a regulariser; the honest control would probably collapse. Third, the representation is a grid of 196 tokens, while the posterior noise, the contrastive term and the log-determinant of J are written for one vector per frame.
- A cheaper way to use pretrained weights (my reading): initialise the LeWorldModel-size encoder from a small pretrained vision transformer and train everything with J. The base, protocol and reference rows stay those of Section 3.1.
- V-JEPA 2-AC and RoboJEPA: encoders of 1 to 2 billion parameters trained on web-scale video (note I). Unfreezing is out of reach.
- Note for the handoff document: the last row of its table in Section 5.8 (a stochastic head on frozen features) is the design the lead has since rejected.

## 4. Not suitable, and why

- TPC (arXiv 2106.07156, ICML 2021): the nearest published loss to V1 (note H), but TensorFlow 2 code with 10 commits and 14 stars, no checkpoints (`VinAIResearch/TPC-tensorflow`, MIT; read), recurrent with reward, and low standing in 2026. A re-implementation sits in DreamerPro's repository (read).
- CVRL (arXiv 2008.02430, CoRL 2020): GPL-3.0, TensorFlow 2.2, 7 commits (`Yusufma03/CVRL`; read); its loss is the contrastive Dreamer with a bilinear critic (note H), which the `infonce` option of `r2dreamer` covers.
- Contrastive Active Inference (arXiv 2110.10083): the reward-free contrastive Dreamer (note H); small tasks; code not checked.
- "Contrastive World Models" (arXiv 2609.22175): no code link on the abstract page; single author; results in figures only (read; note D).
- "No Gaussian Required" (arXiv 2608.17542) main method: contrast over actions is an action-prediction loss, not an information term about the frame; its repository is used in Section 3.2 for the other configuration.
- JEM (arXiv 2610.10013): an image method with an EMA teacher and augmented views; no code or weights found (note K; snippet). Its categorical information term can be re-implemented.
- Content-geometry model of Ren et al. (arXiv 2611.35007): no code found (read; snippet). See V2 rank 4.
- LeJEPA: an image method, not a world model; LeWorldModel is its world-model form (note H). Repository `rbalestr-lab/lejepa` seen in a snippet; licence not read.
- EB-JEPA (arXiv 2602.03604): Apache-2.0 library from Meta with an action-conditioned JEPA that reaches 97 percent on Two Rooms; configuration names carry the tags std, cov, simt, idm, which suggests the PLDM recipe (read). One environment; PLDM and LeWorldModel cover it.
- TD-MPC2: MIT, over 300 checkpoints (note I). Decoder-free, but its representation is shaped by reward and value prediction with a stop-gradient target (memory), so there is no information term to replace; retrained without reward it scores 0.00 on every task of DINO-WM's Table 1 (read).
- IRIS: GPL-3.0, checkpoints released (read). Frames become deterministic discrete tokens and the model predicts tokens by cross-entropy (memory): no posterior noise and no weighted KL. Atari 100k 105 / 29 (read).
- Delta-IRIS: Atari 100k 139 / 53 in TWISTER's table (read); repository not opened; same family as IRIS.
- DIAMOND: MIT, checkpoints released (read). A diffusion model on pixels with no compact representation (memory), so J has nothing to act on.
- UWM: no licence stated; diffusion on a frozen image autoencoder; 96 A100 GPU-hours for pretraining (note I). No per-frame posterior and prior.
- VPP: MIT; 384 to 576 A100 GPU-hours for its video stage on a 1.5-billion-parameter pretrained video model (note I). Above the cost limit, and a pretrained backbone by design.
- V-JEPA 2-AC, RoboJEPA, large JEPA-WMs, DINO-WM as released: predictors on frozen encoders (note I), the design the lead rejected.
- VJEPA (arXiv 2601.14354): needs an EMA target encoder; one linear toy (note H). Var-JEPA (arXiv 2603.20111): needs decoders; synthetic and tabular data (note H). JEDI (arXiv 2605.13013): a diffusion world model for Atari with a stop-gradient target (note H); code not checked.
- PC3 (arXiv 2003.01086): small control domains of 2020 (note D); code not checked.
- "Discrete Codebook World Models for Continuous Control" (arXiv 2503.00653, ICLR 2025): a world model with discrete codes that "performs competitively" with TD-MPC2 and DreamerV3 on continuous control; the abstract page links a project site (`aidanscannell.com/dcmpc`) and no repository, and does not say how the codes are trained (read). It plans with reward and value in the manner of TD-MPC2 (memory). A lead for the categorical form of V1, not checked further.
- Dreamer-CDP (arXiv 2603.07083), NE-Dreamer (arXiv 2603.02765), MuDreamer: decoder-free variants of DreamerV3 (note H; snippet); not opened; Dreamer-CDP uses a stop-gradient target (note H).

## 5. Not verified

- The formulas and weights of the options `infonce` and `dreamerpro` in `NM512/r2dreamer` (only the option names were read), and whether its DreamerV3 reproduction matches the official numbers.
- R2-Dreamer's headline numbers: the text of the paper gives none; they are in figures.
- TWISTER: training time, parameter count, whether the contrastive term can be switched off by configuration, venue (memory).
- STORM: the absence of a licence file was read from the page; the authors' intent is unknown. Its successor OC-STORM was not opened. TWM's page was opened for its licence only; that its codes are computed per frame is from memory.
- LeWorldModel: only its PushT table was read from the paper; the paper's own numbers for TwoRoom, Reacher and Cube were not in the text the tool returned, and the other numbers here come from notes A and D and from papers that re-ran it. Whether the batch normalisation is the last operation of the projector, and how many past frames the predictor reads, need the code.
- DreamerV3: GPU-days per benchmark; the Atari 100k figures are as quoted by TWISTER; the statements on EMA and augmentation are from memory.
- PLDM: environments, cost, checkpoints (the repository page says little).
- Code for the content-geometry paper and for JEM: one search each. A release after 7 December 2026, or under another name, would be missed.
- The contrastive-forecast configuration of the fork: its formula (not in the paper; the code was not read).
- Denoised MDP and RePo: published numbers, RePo's values of beta, RePo's base code.
- Training compute of JEPA-WMs (appendix beyond the first 100,000 characters) and of DINO-WM (not stated in the part read).
- IRIS and DIAMOND: cost per run is not on their pages; their loss descriptions are from memory.
- TD-MPC2: cost of a single-task run; its loss as described is from memory.
- Seen in search summaries only, not opened: Hamiltonian JEPA (arXiv 2609.33497), Delta-JEPA (arXiv 2606.31232), "Toward Physically Grounded JEPA World Models" (arXiv 2609.03565; a snippet gives TwoRoom 100, PushT 98, Cube 87 with inverse-dynamics and state-alignment terms), SD-JEPA (arXiv 2605.31111, code `LucasStill/SD-JEPA`), the token model of arXiv 2502.11537 (discrete tokens, Atari 100k; could matter for the categorical form of V1).
- Licences were read from the sidebar of each GitHub page through the extraction tool, not from the licence files. Star counts are as of 7 December 2026.
- No checkpoint was loaded and no code was run. Every "read" number should be checked against the source table before it is cited in a paper.
- Three of the 45 lookups were left unused.

## Pages opened in this session

GitHub: weipu-zhang/STORM, burchim/TWISTER, zchuning/repo, facebookresearch/denoised_mdp, fdeng18/dreamer-pro, vladisai/PLDM, jackboyla/action-contrastive-jepa, danijar/dreamerv3, VinAIResearch/TPC-tensorflow, Yusufma03/CVRL, NM512/r2dreamer, facebookresearch/eb_jepa, eloialonso/iris, eloialonso/diamond, jrobine/twm.
arXiv abstract pages: 2611.35007, 2609.22175, 2608.17542, 2310.09615, 2603.18202, 2602.03604, 2503.04416, 2301.04104, 2605.21800, 2503.00653.
arXiv full text (first 100,000 characters unless said): 2310.09615 (ar5iv), 2603.19312 (both parts), 2603.18202, 2110.14565 (ar5iv), 2301.04104v2, 2503.04416v2, 2512.24497v3, 2411.04983v2.
Searches (8): code for PLDM; for TPC; for CVRL; for the content-geometry paper; for Robust Predictable Control; for JEM; end-to-end JEPA world models of 2026 with code; decoder-free or discrete-token world models of 2026 with code.
