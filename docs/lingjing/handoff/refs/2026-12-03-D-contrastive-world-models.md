# Prior-work check D: the contrastive, decoder-free latent world model

Date of check: 3 December 2026.

## Bottom line

Most pieces of the design are already published separately. No opened paper puts them together, and three things were not found anywhere: (1) the statement that the contrastive temperature is the injected noise scale, so that the loss reads as prediction error in noise units plus a repulsion term; (2) choosing negatives by role (same video, other videos, nearest in latent space) with a study of what each role does; (3) making the encoder's own Euclidean distance the planner's reachability cost by training with sampled horizons.

The one published head-to-head of a contrastive forward objective against the Gaussian-shape regulariser SIGReg in the same model family is negative: 62.5% against 93.2% success on Push-T (one task, one table, in "No Gaussian Required"). Any claim built on this design has to explain that number.

The strongest precedent is PC3 (2020) and its successor TPC (2021). Both are decoder-free, both use an InfoNCE loss whose score is the latent dynamics density, and both add Gaussian noise of fixed scale to the encoding so the latent space cannot shrink or blow up. A reviewer will read the design as "PC3 with multi-step sampled horizons and structured negatives" unless the write-up says what is different.

## How this was checked, and its limits

- 16 distinct pages were opened (one was a wrong arXiv number for PC3 that turned out to be its predecessor). Four web searches were run.
- Every page was read through a fetch tool that passes the page to a small model and returns its answers. So the quotes and numbers below are as relayed by that tool, not checked by eye against the PDF. Before any number goes into a paper it should be checked against the source table.
- The fetch tool reads the first 100,000 characters of a page. The unread tails are listed in the last section.
- A claim is included only if an opened page supports it. "Abstract only" and "search result only, not opened" are marked.

## The design being checked (for reference)

1. Deterministic encoder; Gaussian noise of fixed scale sigma added to the state once.
2. Action-conditioned predictor rolls the noisy state forward k steps with no further noise; k is sampled.
3. InfoNCE loss: the forecast must pick the encoding of the true frame k steps ahead from a candidate set, with score equal to minus squared distance over 2 sigma squared. The temperature is therefore the noise scale. The loss is squared prediction error in noise units plus a log-sum-exp repulsion term.
4. Candidates chosen by role: same video at other times, other videos, nearest frames in the current latent space.
5. Because horizons are sampled, latent distance should track reachability, and the same distance is the planner's cost.

## Paper by paper

### PC3, "Predictive Coding for Locally-Linear Control" (Shu, Nguyen, Chow, Pham, Than, Ghavamzadeh, Ermon, Bui; arXiv 2003.01086)

Read: full text (ar5iv).

Plain description: a decoder-free latent dynamics model for pixel control that trains the encoder by asking the latent dynamics to pick the true next latent out of a batch, then controls with a classical trajectory optimiser in latent space.

- What it does. The contrastive loss (the paper calls it CPC) uses the latent dynamics density as the score: "exp f(z_{t+1}, z_t, u_t) := F(z_{t+1} | z_t, u_t)". Two more terms are added: a consistency term (log-likelihood of the next encoding under F) and a curvature penalty that keeps the dynamics locally linear. Weights 1, 1 and 7.
- Noise. It adds noise "with fixed variance to the next-state encoding", listed as "Latent noise 0.1" for all domains "without any tuning". The stated reason: the consistency term "can increase arbitrarily simply by collapsing the latent space"; fixed noise bounds the likelihood and makes the contrastive term expand the latent space.
- Negatives: the other transitions in a set of K sampled transitions (batch size 256). No same-trajectory or hard negatives described.
- Horizon: one step. Multi-step ("latent overshooting") is named as future work.
- Control: iLQR in latent space with a quadratic cost on latent distance to the goal encoding.
- Results (percentage of steps in goal; PC3, then the decoder-based PCC, then SOLAR): Planar 74.35 / 56.6 / 68; Balance 99.12 / 91.9 / 67; Swing-up 58.4 / 26.41 / 35.4; Cartpole 96.26 / 94.44 / 91.2; 3-Link 42.4 / 14.17 / 0.
- Match: design points 1 (fixed-scale Gaussian noise on a deterministic encoding), 3 in part (InfoNCE whose score is a Gaussian-dynamics log-density, decoder-free, no EMA or stop-gradient mentioned), 5 in part (latent squared distance to goal is the planning cost).
- Difference: noise goes on the target encoding, not on the state that is rolled forward; one step only; two extra loss terms; in-batch negatives only; no statement that the noise scale is the temperature, no decomposition into prediction error plus log-sum-exp; no claim that latent distance tracks reachability.
- Not verified: the page does not state the variance of F for the main model, nor whether the noise scale equals it, nor whether 0.1 is a standard deviation or a variance.

Side note: arXiv 1909.01506, opened first by mistake, is the predecessor "Prediction, Consistency, Curvature" (Levine, Chow, Shu, Li, Ghavamzadeh, Bui). It has a decoder and no contrastive loss.

### "No Gaussian Required: Contrastive Inverse Dynamics for JEPA World Models" (Boylan, Hokamp; arXiv 2608.17542, 18 Aug 2026)

Read: full text (arXiv HTML), twice.

Plain description: takes the LeWorldModel recipe (pixel encoder plus latent predictor plus the SIGReg Gaussian-shape regulariser), removes SIGReg, and prevents collapse instead with a contrastive loss that asks an inverse-dynamics head to pick the action actually taken out of the batch's actions.

- Loss: forward squared prediction error plus 0.30 times an InfoNCE over actions. Score: minus squared distance between predicted and true action, divided by (tau times action dimension), tau fixed at 0.10. Negatives: all actions in the flattened batch. No ablation on negatives, no temperature sweep reported.
- No target network, stop-gradient, pretrained encoder or reconstruction (abstract). No latent noise, no augmentation mentioned. One-step forward prediction in training.
- Planning: the same CEM planner as LeWorldModel (300 samples, 30 elites, 30 iterations).
- Head-to-head success, three seeds (SIGReg / inverse regression "MTM-MSE" / contrastive inverse "AC-MTM"):
  - TwoRoom: 85.5 / 90.2 / 90.7
  - Reacher: 68.8 / 31.0 (std 26.2) / 68.3
  - PushT: 93.2 / 85.5 / 86.7
  - OGBench Cube: 66.2 / 79.3 / 78.8
  - OGBench Scene: 58.0 / 75.3 / 80.0
- No regulariser at all: 28.0% on TwoRoom.
- The variant closest to our design, "AC-CPC": "an action-conditioned contrastive forward objective that identifies the true future latent among batch negatives rather than identifying the action". Its latent geometry is listed as "Implicit (unit sphere)". It has one number: 62.5% on PushT, against 93.2 (SIGReg), 85.5 and 86.7. The page gives no formula, score, temperature or negative scheme for it, and no explanation of the low number. The authors note it "decodes orientation better but plans worse" (orientation probe R squared 0.655 against 0.514).
- Stated limitations include sensitivity to batch composition, tau and lambda, and that on PushT "weakly controlled variables can be underweighted".
- Match: decoder-free, from pixels, no EMA or stop-gradient, a contrastive term in place of SIGReg, a squared-distance score with a fixed temperature, CEM planning with latent distance.
- Difference: the contrast is over actions, not future states; the temperature is a hyperparameter, not a noise scale; no noise; one step; in-batch negatives only.

### arXiv 2607.25337, listed in the brief as "Temporal-Distance JEPA"

Read: full text (arXiv HTML, v4 dated 1 Dec 2026). The page served under this number is titled "Progress-JEPA: Plan-Aware Representation Learning for Latent World Model Predictive Control" (Bai, Xiong). Whether an earlier version carried the title "Temporal-Distance JEPA" was not checked.

Plain description: LeWorldModel plus a multi-step rollout loss plus a small extra network that is trained to output how many steps apart two frames of the same trajectory are; the planner can use that network as its cost.

- Loss: one-step prediction, rollout prediction averaged over 1 to 5 steps (stop-gradient targets in the main recipe), SIGReg kept (weight 0.09), and a temporal-distance term. The temporal-distance term regresses the head's output to the step gap for same-trajectory pairs, and applies a hinge that pushes goals taken from other trajectories at least a margin away.
- It is not contrastive: no InfoNCE, no temperature. The authors call it "regressive EBM calibration without estimating a partition function".
- The paper notes its cross-trajectory negatives can be false negatives "when trajectories share reachable states". No hard-negative mining.
- Does latent distance track temporal distance: on Push-T held-out pairs, plain LeWorldModel latent L2 has rank correlation 0.65 with temporal separation; the learned head has 0.95.
- Planner cost: the learned head on Two-Room and Reacher; plain latent L2 on Push-T and Cube. With the learned head alone, Push-T drops to 69.0% against 86.0% with L2.
- Matched-protocol success (LeWorldModel / RC-aux / Progress-JEPA): Two-Room 97.4 / 98.6 / 100.0; Reacher 96.0 / 96.8 / 97.0; Push-T 83.6 / 81.4 / 86.0; Cube 68.0 / 81.6 / 82.2.
- Match: design point 5 (a distance that tracks temporal separation, used as planner cost); part of point 4 (same-trajectory pairs and other-trajectory negatives have different roles).
- Difference: the distance is a separate head, not the latent distance itself; regression, not InfoNCE; SIGReg and stop-gradient kept; no noise.

### "Contrastive World Models" (Bonnie Li; arXiv 2609.22175)

Read: full text (arXiv HTML).

Plain description: a Dreamer-style recurrent world model with the pixel decoder replaced by a contrastive loss that makes the latent state plus the coming action sequence identify the encoded future observation out of the batch.

- Loss: InfoNCE between [state, action sequence over h steps] and patches of the encoded future observation, with a bilinear score (no temperature; any scale is inside the learned matrix), plus a KL transition loss and a reward loss.
- Negatives: other batch elements. No hard negatives, no ablation on negatives.
- No decoder, no EMA, no stop-gradient in the proposed method (its "momentum prediction" baseline has both).
- Use: actor-critic trained in imagination, not goal-reaching planning. DeepMind Control (finger-spin, cheetah-run, walker-walk) with and without distracting backgrounds.
- Baselines: Dreamer and momentum prediction only. No SIGReg, LeWorldModel, DINO-WM or PLDM comparison. Results are in figures only; no numbers in the text.
- Match: decoder-free, action-conditioned, contrastive prediction of a future observation h steps ahead, no EMA.
- Difference: recurrent stochastic state with a KL term and rewards; bilinear score; in-batch negatives; no noise-as-temperature; policy learning, not planning with a latent distance.
- Oddity not resolved: the fetch reported a printed submission date of 27 Aug 2026, which does not fit an identifier starting 2609.

### "The Objective Is the Bottleneck: Latent World Models Encode What Their Planners Cannot Use" (Singh; arXiv 2608.12959, 13 Aug 2026)

Read: full text (arXiv HTML).

Plain description: a diagnosis of LeWorldModel on the TwoRoom task showing that the latent contains the agent's position but the planner's cost (squared latent distance to the goal) does not rank states by how far they are, and that swapping in a small learned steps-to-goal network fixes long-range planning without retraining the model.

- Evidence: squared latent distance correlates with true distance at r = 0.426, flattens past about 80 units and inverts past about 120; a linear probe reads position at R squared 0.9922.
- The learned temporal-distance cost: a small MLP on frozen latents that takes (state, goal) and predicts the frame separation of same-episode pairs, symmetrised. It appears to be plain regression; the exact loss is not stated. No negatives, no contrastive form.
- Numbers (one checkpoint, start-goal offset 100, budget 150): published cost 26.0%, decoded-position cost 88.0%, learned temporal cost 98.0%. On the original authors' released weights the picture differs: published cost 14.0%, decoded-position cost 70.0%, learned temporal cost 34.0%.
- Also: the latent distance charges about 4% less to cross the wall at matched spatial separation, where the learned cost charges about 24% more.
- Limits: one environment, one seed per checkpoint, nothing retrained.
- Match: it is the motivation for design point 5 (a SIGReg-trained latent distance does not track reachability; a temporal-distance cost does).
- Difference: a post hoc head on a frozen model, not a training objective; regression, not contrastive.

### C-SWM, "Contrastive Learning of Structured World Models" (Kipf, van der Pol, Welling; arXiv 1911.12247)

Read: full text (ar5iv).

Plain description: an object-slot world model trained without a decoder by pulling the predicted next latent to the true next latent and pushing one randomly drawn state at least a margin away.

- Loss: energy = squared Euclidean distance between (z_t + T(z_t, a_t)) and z_{t+1}, multiplied by 0.5 / sigma squared with sigma = 0.5 fixed (appendix D.4); plus a hinge max(0, 1 minus the same energy for a negative state). The negative is one state "sampled at random from the experience buffer". This is a margin loss, not InfoNCE.
- The appendix says the spread of the embeddings is controlled by the sigma scaling, and that a hinge on both terms did worse because it can be minimised by inflating embedding norms.
- No noise, no decoder, no EMA, no stop-gradient, no augmentation. One-step training.
- Evaluation: ranking of the true future state among reference states after 1, 5 and 10 rollout steps (Hits at 1, mean reciprocal rank). No planning; planning is named as future work.
- Match: decoder-free, action-conditioned, contrastive, squared distance written in units of a fixed sigma.
- Difference: hinge with a single random negative; sigma is only a scale, no noise is injected; no study of negative choice; no planning.

### TPC, "Temporal Predictive Coding for Model-Based Planning in Latent Space" (Nguyen, Shu, Pham, Bui, Ermon; arXiv 2106.07156)

Read: full text (ar5iv), twice.

Plain description: PC3's idea moved into a Dreamer-style recurrent world model: no decoder, the recurrent dynamics must pick the true encoded observation out of the batch, and control is by an actor-critic trained in imagination.

- Loss: temporal contrastive term with the recurrent transition density as the score (same tie as PC3), a consistency term, a "static" contrastive term that keeps the encoder informative about its own input (Gaussian score with fixed variance 0.2), and a reward term.
- Noise: "We use a fixed Gaussian noise N(0, 0.2 squared) to add to the future latent code when computing temporal CPC", following PC3, to balance the shrinking pull of consistency against the expanding pull of the contrastive term. The authors say this alone was "insufficient", which is why the static term was added; removing the static term failed on all three tasks tested.
- Negatives: other samples in a batch of 250, described as contexts "from unrelated trajectories". No ablation on negatives.
- Results: on six DeepMind Control tasks with natural-video backgrounds, Dreamer fails on all six; TPC is competitive with or better than the contrastive baseline CVRL. Numbers are in figures.
- Match: design points 1 and 3 in the same partial sense as PC3; decoder-free; action-conditioned.
- Difference: recurrent stochastic state; noise on the target side; four loss terms; policy learning, not goal-reaching planning with a latent distance. The paper does not call the variance a temperature and does not say the noise scale and the score's variance are the same quantity (as reported they are not: variance 0.2 against standard deviation 0.2).

### CPC|Action (Guo, Azar, Piot, Pires, Munos, "Neural Predictive Belief Representations"; arXiv 1811.06407)

Read: abstract only.

Plain description: contrastive predictive coding of future observations conditioned on the actions taken, used to learn a summary of history in partially observed 3D mazes.

- The abstract says multi-step prediction and action conditioning are "critical for accurate belief representations" in visually complex environments. Representations are judged by probing for position and similar state, not by planning.
- Match: design point 2 in part (action-conditioned, multi-step contrastive prediction).
- Difference: no planner, no latent distance cost. The name "CPC|Action" does not appear in the abstract; architecture details not read.

### Contrastive RL, "Contrastive Learning as Goal-Conditioned Reinforcement Learning" (Eysenbach et al.; arXiv 2206.07568)

Read: full text (ar5iv), last 26,000 characters unread.

Plain description: a model-free goal-reaching method in which a contrastive classifier between (state, action) and a future state is itself the value function.

- Score: inner product of a (state, action) embedding and a goal embedding. Main objective is binary NCE; an InfoNCE variant is in the appendix. No temperature.
- Positives: a future state at a geometrically distributed offset (the discounted state occupancy). Negatives: future states of other batch items.
- Result: the optimal score is the log ratio of the discounted probability of reaching the goal to the goal's marginal probability, which is the goal-conditioned Q-function up to a goal-dependent constant.
- No world model, no planner, no augmentation, no target networks.
- Match: the source of design point 5's logic (sampled, geometric horizons make a contrastive score measure reachability); other-trajectory negatives.
- Difference: model-free; inner product, not distance; the score, not a latent distance, carries reachability.

### "Learning Temporal Distances: Contrastive Successor Features Can Provide a Metric Structure for Decision-Making" (Myers, Zheng, Dragan, Levine, Eysenbach; arXiv 2406.17098)

Read: full text (arXiv HTML), last 36,000 characters unread. The fetch did not see the title on the page; authors and content match.

Plain description: shows how to turn the contrastive score above into a proper distance between states that obeys the triangle inequality even when dynamics are random.

- The "successor distance" is the log ratio of the discounted probability of being at the goal starting from the goal to that starting from the state. Theorem 3.4: it is a quasimetric (triangle inequality holds; it need not be symmetric).
- The raw contrastive score is not a valid distance: "a distance defined in this way does not satisfy the identity property". The fix is to subtract a goal-dependent term. Their one-step method uses score = c(goal) minus an asymmetric learned distance.
- Model-free; state inputs (2D navigation, AntMaze); no world model or planner.
- Match: design point 5's target (a learned distance that means temporal reachability).
- Difference, and a caution for point 5 (my reading): the valid form needs a goal-dependent offset and an asymmetric distance. A symmetric squared Euclidean distance between two encodings with no offset is not that form, so "latent distance tracks reachability" would be an empirical claim, not one that follows from this theory.

### Wang and Isola 2020 (arXiv 2005.10242)

Read: full text (ar5iv), first 100,000 characters.

- Confirmed. Theorem 1: as the number of negatives M grows, the InfoNCE loss minus log M tends to minus (1/tau) E[f(x) dot f(y)] over positive pairs (alignment) plus E_x log E_x' exp(f(x') dot f(x) / tau) (uniformity).
- Assumptions: features normalised to the unit sphere; tau is "a scalar temperature hyperparameter". The paper argues normalisation is needed because otherwise the softmax "can be made arbitrarily sharp by simply scaling all the features".
- It does not relate tau to a noise scale and does not treat unnormalised latents with a squared-distance score.

## Found by search and opened

### "Inference via Interpolation: Contrastive Representations Provably Enable Planning and Inference" (Eysenbach, Myers, Salakhutdinov, Levine; arXiv 2403.04082)

Read: full text (arXiv HTML).

Plain description: temporal contrastive learning with a squared-distance score gives a latent space in which the distribution over intermediate states between a start and a goal is Gaussian in closed form, so a plan is roughly a straight-line interpolation.

- Score: minus one half the squared distance between A psi(x0) and psi(x), symmetrised InfoNCE, no temperature (scale fixed at 1), with the expected squared norm of the representation constrained; the marginal over representations is assumed isotropic Gaussian.
- It states that the objective "can be decomposed into an alignment term and a uniformity term" after Wang and Isola, with the uniformity term a log-mean-exp over pairwise Gaussian kernels, read as a negative entropy estimate.
- Positives from the discounted future; negatives in-batch. No actions in the main analysis, no noise, state inputs. Maze success on the hardest goals rises from 18% to 84% with planned waypoints.
- This is the closest published statement to design point 3's reading of the loss, and to point 5 (a Euclidean latent in which squared distance is a log probability of the future and planning uses that geometry). It lacks the action-conditioned rollout, pixels, the noise, and the noise-as-temperature identification.

### "Predictive but Not Plannable: RC-aux for Latent World Models" (Li, Li, Maeda, Ogawa, Haseyama; arXiv 2605.07278)

Read: full text (arXiv HTML), last 49,000 characters unread.

Plain description: LeWorldModel with a multi-horizon prediction loss and an extra classifier that says whether a goal is reachable from a state within a given step budget; the planner's distance cost is scaled down for goals the classifier calls reachable.

- Loss: weighted multi-horizon squared prediction error, SIGReg kept, plus a binary cross-entropy reachability loss. Not InfoNCE; no temperature.
- Pairs by role: positives are same-trajectory pairs within the budget; "trajectory-induced temporal hard negatives" are same-trajectory pairs beyond the budget; batch negatives are targets from other trajectories; predicted rollout latents are paired with encoded targets. No nearest-in-latent negatives. No ablation that removes one negative type at a time.
- Matched success (continued-training LeWorldModel / RC-aux): TwoRoom 88.8 / 98.0; Reacher 82.8 / 87.2; Push-T 91.2 / 90.8; Wall 52.8 / 83.6; Cube 72.8 / 76.0.
- Closest published thing to design point 4, but on a side classifier with SIGReg kept.

### Two theory pages for question B

- "Learning ABCs" (Murphy, Jampani, Ramalingam, Makadia; arXiv 2103.03240), full text: with a squared L2 similarity, "the square root of the temperature is the characteristic length scale". Noise of a scale tied to the temperature is added to trained embeddings only in an after-the-fact information analysis, not in training. Not about dynamics.
- "Contrastive Learning Inverts the Data Generating Process" (Zimmermann, Sharma, Schneider, Bethge, Brendel; arXiv 2102.08850), first 100,000 characters: for unnormalised latents it uses score = minus distance over tau and matches it to an assumed positive-pair distribution that is exponential in the same distance, with a width parameter; it gives the alignment-plus-entropy decomposition for that case. It does not call tau a noise scale, and the noise is a property of the data, not something injected.

## Search results only, not opened

LeWorldModel (2603.19312); a paper on "physical representation laziness" in LeWorldModel (2609.04264); EB-JEPA library (2602.03604); "Do Latent World Models Really Select the Right Actions?" (2609.05461); "Reinforced Planning with Latent World Models" (2608.18669); "Supervise What Decides Success" (2610.01224); "Long-Horizon Planning with Latent World Models via Graph Anchors" (2611.34509); "Fast LeWorldModel" (2606.26217); "Do-JEPA" (2609.37378); a Hugging Face model card "EpiWM" that replaces SIGReg with a non-contrastive score. None of the search summaries described a pixel JEPA world model with an InfoNCE forward loss in place of SIGReg beyond the AC-CPC variant above.

## Answers

### A. Which design points are already published

1. Deterministic encoder plus fixed-scale Gaussian noise on the latent: PC3 (2020) and TPC (2021). Both put the noise on the encoding being predicted, not on the state that is rolled forward.
2. Action-conditioned multi-step prediction with a contrastive target: CPC|Action (2018, abstract only) and Contrastive World Models (2026). Multi-horizon rollout losses without a contrastive target: RC-aux, Progress-JEPA. Geometric sampling of the positive's horizon: Contrastive RL, Myers et al., Inference via Interpolation (none of them roll a predictor). The exact combination (noisy state rolled a sampled k steps, contrast at step k) was not found.
3. InfoNCE as the anti-collapse term of a decoder-free pixel world model: PC3, TPC, Contrastive World Models; in place of SIGReg in the LeWorldModel family: No Gaussian Required (over actions; and over future latents as the AC-CPC variant). Squared-distance score with a fixed scale: C-SWM (hinge), Inference via Interpolation (InfoNCE), No Gaussian Required (action space). The alignment-plus-uniformity reading: Wang and Isola (sphere), Zimmermann et al. and Inference via Interpolation (unnormalised, distance score).
4. Negatives by role: not published as a design for the world-model loss. RC-aux and Progress-JEPA use same-trajectory and other-trajectory pairs differently, but for a side head.
5. A contrastive score that measures reachability because horizons are sampled: Contrastive RL, Myers et al. (model-free). A temporal-distance cost for a latent world-model planner: Singh, Progress-JEPA, RC-aux (all separate heads). Planning with plain latent distance: PC3, LeWorldModel family. The encoder's own distance trained to be the reachability cost was not found.

### B. Is "temperature equals a fixed channel-noise scale" stated anywhere

Not in any page opened. The nearest statements are:

- PC3 and TPC: fixed noise plus a Gaussian-density score, with the noise explained as what stops the latent space from collapsing or expanding freely. No mention of temperature, and no statement that noise scale and score variance are one quantity.
- C-SWM: squared distance multiplied by 0.5 / sigma squared with fixed sigma; no noise.
- Inference via Interpolation: squared-distance InfoNCE with the scale fixed at 1, decomposed into alignment plus a log-mean-exp uniformity term; no noise.
- Learning ABCs: square root of temperature is the length scale of the embedding; noise tied to it only in analysis.
- Zimmermann et al.: temperature paired with the width of an assumed positive-pair distribution in the data.

So the identification itself looks unstated, but it is a short step from PC3. My reading: it is safe to present as a clarifying observation, risky to present as the main novelty.

### C. Is choosing negatives by role studied for a world model

No study was found. Every opened contrastive world model uses in-batch negatives (PC3, TPC, Contrastive World Models, No Gaussian Required) or one random buffer state (C-SWM), with no ablation. RC-aux is the only one that names roles (same-trajectory beyond-budget "temporal hard negatives", other-trajectory batch negatives) and it reports no ablation over them. Nearest-in-latent hard negatives did not appear in any opened paper. Two cautions were reported: other-trajectory negatives can be false negatives when trajectories share reachable states (Progress-JEPA), and same-trajectory negatives can be false negatives when a shorter unobserved path exists (RC-aux).

### D. Planning success of contrastive against SIGReg-style models

- Contrastive forward objective against SIGReg, same model family: one number. AC-CPC 62.5% against SIGReg 93.2% on Push-T (No Gaussian Required, table 7). No other task, no formula given, unit-sphere latents.
- Contrastive inverse-dynamics objective against SIGReg (same paper, three seeds): better on TwoRoom (90.7 against 85.5), Cube (78.8 against 66.2) and Scene (80.0 against 58.0); equal on Reacher (68.3 against 68.8); worse on Push-T (86.7 against 93.2).
- Contrastive World Models and TPC compare only with Dreamer-type baselines, in figures. PC3 compares with decoder-based models (numbers in its entry).
- Non-contrastive additions on top of SIGReg (Progress-JEPA, RC-aux) gain mostly on TwoRoom, Wall and Cube and do not gain on Push-T.
- The SIGReg baseline itself moves a lot between papers' protocols: LeWorldModel Push-T is reported as 93.2, 90.4, 83.6 and 96; TwoRoom as 85.5, 88.8, 97.4 and 87. Cross-paper comparison is not meaningful; only matched tables are.

A pattern worth noting (my reading): Push-T is where every alternative to plain SIGReg plus latent L2 fails to help (AC-CPC 62.5, contrastive inverse 86.7 against 93.2, Progress-JEPA's learned cost 69.0 against 86.0, RC-aux minus 0.4). The No Gaussian Required authors attribute their case to weakly controlled variables (the pushed block) being underweighted.

### E. What is left that could be claimed as new

Not found in any opened paper, in decreasing order of how defensible it looks (my judgment):

1. Role-based candidate sets for the world-model loss, with an ablation showing what each role puts into the state (same-video negatives for moving content, other-video negatives for scene identity, nearest-in-latent for sharpness). Nothing published studies this.
2. A single latent distance that is both the training score and the planner's reachability cost, obtained by sampled-horizon contrastive rollout, with no separate distance head. Published alternatives all add a head. The Myers et al. result is the objection to prepare for: a symmetric distance without a goal offset is not a valid temporal distance in general.
3. A matched comparison in which a contrastive forward objective equals or beats SIGReg on the standard planning tasks. The only published data point is negative, so a positive result would be new, and it needs an account of why AC-CPC failed (candidates the design already differs on: unit-sphere latents, in-batch negatives only, one-step prediction, no noise).
4. The noise-scale-as-temperature identification and the "prediction error in noise units plus repulsion" form, which removes the temperature as a tuned knob. Unstated as far as this check went, but close to PC3 and to Inference via Interpolation.

The combination (multi-step sampled horizon, noise on the rolled state, structured negatives, goal-reaching planning on the LeWorldModel benchmark tasks) was not found as a whole.

## What could not be verified

- Everything was read through a summarising fetch tool; no number was checked by eye against a PDF table.
- arXiv 2607.25337 is titled "Progress-JEPA" in the version served; the "Temporal-Distance JEPA" title was not confirmed.
- arXiv 2609.22175: the reported submission date (27 Aug 2026) does not fit the identifier.
- PC3: the variance of the dynamics density, and whether the 0.1 noise is the same quantity.
- TPC: the formula of the static contrastive term is not written out in the paper.
- AC-CPC: no formula, one task.
- CPC|Action: abstract only.
- Unread tails (past 100,000 characters): Progress-JEPA (about 7,000 characters, appendix E onward), Contrastive RL (26,000), Myers et al. (36,000), Wang and Isola (90,000, appendices), RC-aux (49,000), Zimmermann et al. (46,000), Inference via Interpolation (6,000).
- Coverage: four searches. No search of OpenReview or conference proceedings, and none of the "search results only" papers was opened, so a 2026 paper that does exactly this design could have been missed.

## Sources opened

- https://ar5iv.labs.arxiv.org/html/2003.01086 (PC3)
- https://ar5iv.labs.arxiv.org/html/1909.01506 (PCC, opened by mistake)
- https://arxiv.org/html/2608.17542 (No Gaussian Required)
- https://arxiv.org/html/2607.25337 (Progress-JEPA)
- https://arxiv.org/html/2609.22175 (Contrastive World Models)
- https://arxiv.org/html/2608.12959 (The Objective Is the Bottleneck)
- https://ar5iv.labs.arxiv.org/html/1911.12247 (C-SWM)
- https://ar5iv.labs.arxiv.org/html/2106.07156 (TPC)
- https://arxiv.org/abs/1811.06407 (CPC|Action, abstract)
- https://ar5iv.labs.arxiv.org/html/2206.07568 (Contrastive RL)
- https://arxiv.org/html/2406.17098 (Myers et al.)
- https://ar5iv.labs.arxiv.org/html/2005.10242 (Wang and Isola)
- https://arxiv.org/html/2403.04082 (Inference via Interpolation)
- https://arxiv.org/html/2605.07278 (RC-aux)
- https://ar5iv.labs.arxiv.org/html/2103.03240 (Learning ABCs)
- https://ar5iv.labs.arxiv.org/html/2102.08850 (Zimmermann et al.)
