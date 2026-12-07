# A. Papers that evaluate, audit or critique world models for control (2024 to 2026)

Survey date: 3 December 2026. Scope: papers that measure existing world models (not papers whose main point is a new model), for control, robotics and physical understanding, covering both joint-embedding predictive (JEPA) latent models and reconstruction or video-generation models.

## How to read this report

Every entry carries an access tag that says how much of the paper was actually read.

- **full text**: the arXiv HTML page was opened and read. Where the page was longer than the reader could take in one pass, the tag says "first part", and claims come only from that part.
- **abstract only**: only the arXiv abstract page or the conference poster page was opened.
- **not opened**: the claim rests on a search-result snippet. Treat as a lead, not a finding.

A statement marked "my reading" is a judgment, not something a page states.

## Bottom line

1. The planned paper's territory is no longer empty. Between June and November 2026 at least fifteen preprints and workshop papers appeared that diagnose why latent world models fail to plan. Most of them study the same two small models (LeWorldModel and DINO-WM) on the same four toy tasks (PushT, TwoRoom, Reacher, OGBench-Cube), take fixed released checkpoints, and substitute a true quantity for one learned part to see what recovers. The exceptions use Meta-World, RoboCasa, BridgeData or DeepMind Control.
2. What none of them does: follow the competence along training length, model size, data and readout size; place every measurement between a randomly initialised floor and a true-state ceiling; put JEPA and reconstruction models under one matched protocol; or state the observational versus interventional distinction formally and measure both errors on the same model.
3. The causal lens has one direct precedent, "The Intervention Gap in Latent World Models" (Vakalis, August 2026), which defines the environment's response with the do-operator and measures whether a model's imagined effects match matched real interventions. It covers two tasks, reports no planning outcome, and does not treat confounding by the data-collecting policy. On the video-model side, several 2026 benchmarks test "does the model follow actions the demonstrations never took" (MiraBench, WorldEcho, DreamTrue, FACT), without causal formalism.
4. The one established "what matters" study for JEPA world models is Terver et al. (Meta, December 2025). It sweeps design choices on frozen pretrained encoders in order to build a better model. It has no anti-collapse comparison, no end-to-end training, no floor or ceiling, and no reconstruction baseline.

---

## 1. Papers

### 1A. JEPA latent world models: the systems and the studies made by their own authors

**What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?**
Terver, Yang, Ponce, Bardes, LeCun (Meta FAIR, Inria, NYU). arXiv 2512.24497, December 2025, version 3 of 18 May 2026. The authors call the model family "JEPA-WM".
Opened: https://arxiv.org/html/2512.24497v3 (full text, all three parts).
What it is: a design-choice sweep for action-conditioned predictors trained on top of a frozen pretrained image or video encoder, scored by goal-reaching success under planning.
Setup: components varied are the planner (cross-entropy method, Nevergrad, Adam, gradient descent, each with L1 or L2 cost), the number of rollout steps in the training loss (1, 2, 3, 6), proprioception on or off, context length 1 to 14, the frozen encoder (DINOv2 small, base, large; DINOv3; V-JEPA; V-JEPA 2), five ways to feed the action to the predictor, predictor depth 3 to 12, and training data at 2, 10, 50 and 100 percent. Tasks: PointMaze, Wall, PushT, two Meta-World reaching tasks, DROID (real robot data, scored offline) and two RoboCasa tasks zero-shot.
Findings: (1) Sampling planners with L2 cost win; gradient planners get stuck on the 2D navigation tasks. (2) Two-step rollout training beats teacher forcing, more steps hurt in simulation and help on DROID. (3) Image encoders (DINO) beat video encoders (V-JEPA) for planning. (4) Surprising: larger encoders and deeper predictors do not help on the simulated tasks, only on DROID and RoboCasa. (5) Surprising: no validation metric reliably predicts success. The best correlate is the planning objective itself; rank correlations with success are about 0.75 to 0.86 on PushT and Wall and about 0.4 to 0.5 on Meta-World. The authors give as reasons that the planner samples actions outside the data and that "success at the planning task is not an immediate consequence" of faithful rollouts.
Leaves open: no end-to-end training and no anti-collapse term (the encoder is always frozen); no randomly initialised encoder, no true-state planner, no reconstruction-based baseline in its own experiments; compute is not varied (iterations are held fixed while data shrinks); all predictors are deterministic.
Relevance: the closest established competitor on "what matters". It answers "which choices make a better model", not "where does the competence come from".

**DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning**
Zhou, Pan, LeCun, Pinto. arXiv 2411.04983, November 2024, version 2 February 2025.
Opened: https://arxiv.org/html/2411.04983v2 (full text).
What it is: a predictor trained on frozen DINOv2 patch features, planned with the cross-entropy method toward a goal image.
Findings relevant here: its Table 1 is the most cited JEPA versus reconstruction comparison. IRIS, DreamerV3 and TD-MPC2 were retrained on the same offline data with reward removed. PushT success: DINO-WM 0.90, DreamerV3 0.30, IRIS 0.32, TD-MPC2 0.00. But DreamerV3 reaches 1.00 on both Maze and Wall (DINO-WM 0.98 and 0.96), and TD-MPC2 scores 0.00 on every task, which says the reward-free adaptation broke it. Adding a decoder loss on PushT lowers success from 0.92 to 0.80.
Leaves open: parameters, compute and tuning effort of the baselines are not matched or reported; no state-based ceiling; no random encoder (the encoder ablation swaps in other pretrained encoders).
Relevance: shows that the standard "JEPA beats reconstruction" evidence is not a matched comparison.

**V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning**
Assran et al. (Meta). arXiv 2506.09985, June 2025.
Opened: https://arxiv.org/html/2506.09985 (full text, first part) and abstract.
What it is: a video encoder pretrained on over 1 million hours of video, plus V-JEPA 2-AC, an action-conditioned predictor trained on under 62 hours of DROID robot video and used for zero-shot planning to image goals.
Findings relevant here: against the Cosmos video model used as a planner in one lab, V-JEPA 2-AC reaches 80 percent on cup pick-and-place where Cosmos reaches 0, and needs 16 seconds per action against 4 minutes. The comparison is not matched: Cosmos was pretrained on 20 million hours of video and was given 80 samples per refinement step against 800.
Leaves open: sensitivity to camera position, long horizons, image goals only (all stated by the authors).

**Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models (PLDM)**
Sobal, Zhang, Cho, Balestriero, Rudner, LeCun. arXiv 2502.14819, version 4 October 2025; NeurIPS 2025 poster per search listing.
Opened: https://arxiv.org/html/2502.14819v4 (full text, first part).
What it is: an end-to-end JEPA world model kept from collapsing by a variance, covariance, time-similarity and inverse-dynamics loss (a VICReg-style recipe), compared with five other methods (four model-free goal-conditioned methods and one zero-shot reinforcement-learning method) on 23 navigation datasets that vary data quality, quantity and coverage.
Findings: model-free methods win with plentiful good data; the planner is the only method that reliably succeeds on held-out maze layouts. Loss ablation on Two-Rooms: full 98.0 percent, no variance term 13.4, no covariance term 29.2, no time-similarity 71.0, no inverse dynamics 98.0 (75.5 on the maze).
Leaves open: navigation only; the DreamerV3 comparison is in an appendix that was not read.

**LeWorldModel (LeWM): Stable End-to-End Joint-Embedding Predictive Architecture from Pixels**
Maes, Le Lidec, Scieur, LeCun, Balestriero. arXiv 2603.19312, March 2026; NeurIPS 2026 poster per search listing.
Opened: https://arxiv.org/html/2603.19312 (full text, both parts).
What it is: a 15-million-parameter JEPA trained end to end from pixels with two loss terms, next-embedding prediction and SIGReg (a regulariser that pushes the embedding distribution toward an isotropic Gaussian along random projections).
Findings relevant here: ablations on PushT only: predictor size (tiny 80.7, small 96.0, base 86.7), dropout (0.0 gives 78, 0.1 gives 96), decoder loss (96.0 without, 86.0 with), planner (cross-entropy method 96, Adam 84, plain gradient descent 26). Linear and MLP probes for agent position, block position and block angle; a frozen DINOv2 model is often better on linear probes. Surprise rises for teleported objects, not for colour changes.
Leaves open: no comparison among regulariser families (SIGReg versus VICReg versus stop-gradient or moving-average teacher) in what was read; no random encoder; no state ceiling; no Dreamer or TD-MPC2 run.

**RoboJEPA: Scaling Robotic Latent World Models**
Zholus, Beltran-Velez, Yuan, Chandar, Nagarajan, Severo, Sinha, Drozdzal, Romero Soriano, Bohg, Ballas, Assran. arXiv 2610.10515, 7 October 2026.
Opened: https://arxiv.org/html/2610.10515 (full text, first part) and abstract.
What it is: a scaling study of the action-conditioned predictor (22 million to 8 billion parameters, 2e19 to 9.5e22 training floating-point operations) on a frozen V-JEPA 2.1 encoder, with data from 12 robot embodiments.
Findings: (1) "Imagination error" (per-token L1 distance between predicted and encoded features over a 9-step rollout on held-out data) follows a second-order power law in compute and extrapolates to the 4 and 8 billion models. (2) Planning abilities appear at compute thresholds: reaching near 1e20, obstacle avoidance near 1e21, pushing near 1e22. (3) The abstract says imagination error is "strongly correlated" with planning; no correlation coefficient was found in the part read. Real robot: the 8 billion model grasps at 67 percent against 22 for a vision-language-action policy given text goals, a comparison the authors call contextual.
Leaves open: encoder frozen, so the law covers the predictor only; data is not a separate axis; the encoder was chosen because V-JEPA 2 "did not show predictable scaling"; no anti-collapse or end-to-end ablation.
Relevance: the scale axis is taken for one model family. Its claim that rollout error is a reliable proxy for planning conflicts with Terver et al. and with the diagnostic papers in 1B. That conflict is an opening for an analysis paper.

**The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps**
Ren, Wang, Hoang, Kuang, LeCun. arXiv 2611.35007, 19 November 2026.
Opened: https://arxiv.org/html/2611.35007 (full text, first part) and abstract.
What it is: a comparison of anti-collapse terms for end-to-end JEPA world models, scored on "content" (linear readout of state factors), "geometry" (rank correlation between latent distance and true distance, path smoothness) and planning, followed by two proposed regularisers: SVReg (a one-sided floor on variance along random directions) and Slow SVReg (the same plus a slowness term and a gated residual predictor).
Findings: stop-gradient gives poor geometry; SVReg gives good geometry and loses slowly changing content such as cube height. Planning success in percent, stop-gradient / SVReg / Slow SVReg: U-maze with hard goals 65.0 / 96.4 / 98.7, Cube 80.4 / 76.9 / 89.1, PushT 44.0 / 75.0 / 87.3. An untrained encoder is the control in the city-walk experiment (position error 25.9 m against 1.6 m).
Leaves open: no reconstruction baseline; no true-state planner; moving-average teacher appears only in related work; probes are linear only; some gains are within seed variance (the authors say so).
Relevance: already measures "what the state contains" and "do latent distances follow physical distances" together with planning. It does so to motivate a method.

**stable-worldmodel-v1: Reproducible World Modeling Research and Evaluation**
Maes, Le Lidec, Haramati, Massaudi, Scieur, LeCun, Balestriero. arXiv 2602.08968, February 2026.
Opened: https://arxiv.org/html/2602.08968 (full text).
What it is: a library with 16 environments, 4 baselines, re-implemented planners, and per-environment "factors of variation" (colours, sizes, physical properties) for robustness tests.
Findings: surprising robustness numbers for DINO-WM on PushT: 94.0 percent from expert-demonstration states, 12.0 percent from random-policy states, and 4.0 to 20.0 percent under zero-shot changes such as agent size or anchor colour.
Leaves open: one model, one task; a standard benchmark is announced as future work.
Relevance: infrastructure we would likely build on; the robustness axis has a first data point only.

**Causal-JEPA: Learning World Models through Object-Level Latent Masking**
Nam, Le Lidec, Maes, LeCun, Balestriero. arXiv 2602.11389, February 2026; ICML 2026.
Not opened (search snippet). A method paper: masking object slots is argued to act like a latent intervention. Planning is tested on PushT only. It does not evaluate interventions on actions.

### 1B. The 2026 wave of diagnostics for latent planning

Already known to us and not re-read: Zhang and Li 2609.05461 ("Do Latent World Models Really Select the Right Actions?"), Wang et al. 2608.18746 ("Decision-Metric Alignment in Latent World Models", title page opened), Cheung and He 2610.19375 ("One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models"), Yu et al. 2606.15032 (position paper), Haoran Li "Where Does Latent Planning Fail? Controlled Bottleneck Attribution for World-Model Planning" (NeurIPS 2026 workshop), Xing et al. 2507.05169. Nothing found contradicts what we had recorded about them.

**When Low Prediction Error Misleads Planning: Diagnosing Representation, Dynamics, and Decision Failures in Latent World Models**
Min, Li, Xu, Du (University of Florida). arXiv 2610.05550, 4 October 2026.
Opened: https://arxiv.org/html/2610.05550v1 (full text, first half).
What it is: an exact split of latent prediction error into the part shared by all candidate action sequences from one start ("center") and the part that differs between candidates ("action-relative response"), with oracle repairs of each part.
Setup: LeWM, PLDM, a frozen-DINOv2 JEPA, DreamerV3 and DINO-WM, final checkpoints, on PushT, TwoRoom, Reacher, Cube; candidates branch from identical simulator states; a preregistered replication on 2,048 new PushT starts.
Findings: (1) The shared part is 68 to 89 percent of 5-step latent error on the four tasks, yet in six of sixteen model-task cells repairing the action-dependent part improves the ranking of actions more while leaving more error. (2) Squared-error training can lower error by shrinking the response to actions instead of correcting its direction. (3) Surprising control: removing LeWM's regulariser lowers 5-step error by four orders of magnitude while closed-loop success falls on every task. (4) Closed-loop gains from the objective change were not confirmed (all intervals cross zero).
Leaves open: fixed checkpoints, no scale axis; one candidate proposer; a random-encoder control was not seen in the part read.
Relevance: the broadest of the diagnostics and the only one found that puts a reconstruction model (DreamerV3) beside JEPA models under one diagnostic.

**ATM: Why Latent World Models Can Fail to Plan**
Chen, Zhang, Xiao, Cai, Yu, Bu, Li, Wang. arXiv 2606.09028, version 2 of 30 September 2026.
Opened: https://arxiv.org/html/2606.09028 (full text).
What it is: a diagnostic that asks how well a small network can recover the action from a pair of consecutive latents, on real and on predicted transitions.
Findings: on OGBench-Cube, rank correlation with planning success rises from 0.50 for prediction loss to 0.81 for this action-recoverability score; adding an inverse-dynamics loss lifts LeWM from 74 to 84 percent on Cube.
Leaves open: no oracle or random controls, no scale, a per-task fitted coefficient.

**The Objective Is the Bottleneck: Latent World Models Encode What Their Planners Cannot Use**
Singh (independent). arXiv 2608.12959, 13 August 2026.
Opened: https://arxiv.org/html/2608.12959 (full text).
What it is: a single-environment study (LeWM on TwoRoom, no training, laptop CPU) separating predictor quality, representation content and the planner's cost.
Findings: position is linearly decodable with R² 0.99 and the predictor stays informative three times farther than the planner looks, yet latent distance correlates only 0.43 with true distance and turns negative beyond a range. Surprising: the checkpoint with the best one-step error plans worst (26 percent against 80). Replacing only the cost lifts success from 26 to 88 percent (position-decoded cost) or 98 percent (learned temporal-distance head).
Leaves open: one environment, one seed per checkpoint.

**Search or Scoring? Diagnosing Why Visual World-Model Planners Fail**
Jia and 12 co-authors. arXiv 2611.25347, 19 November 2026.
Opened: https://arxiv.org/abs/2611.25347 (abstract only).
What it is: a procedure that tells apart a planner that never tried a good action (search failure) from a cost that ranked a bad action first (scoring failure), on PushT, Wall, Meta-World and RoboCasa with three world models (the abstract names DINO-WM and JEPA-WM as examples of the class; the exact three were not confirmed).
Findings: PushT and Wall fail mostly by search; Meta-World and RoboCasa mostly by scoring. On Meta-World the cost separates success from failure on real outcomes (AUROC 0.94) and is at chance on predicted outcomes (0.54).

**The Planning Limits of Latent World Models**
Alrasheed, Azam, Akhtar. arXiv 2609.39235, 30 September 2026.
Opened: https://arxiv.org/abs/2609.39235 (abstract only).
What it is: action-conditioned predictors on five frozen video or image encoders (V-JEPA 2, V-JEPA 2.1, VideoMAEv2, VideoPrism, DINOv2), tested on Meta-World and BridgeData V2 for how far ahead a goal can be before action ranking breaks.
Findings: with 5-step rollouts the model ranks actions reliably only for targets 5 to 10 steps ahead, while goals lie 16 to 53 steps away. Surprising: an 81 times larger predictor and longer-rollout training do not extend the range, and with the real simulator in place of the predictor success still falls from 92 to 41 percent as the target moves from 5 to 20 steps ahead. Choosing among eight actions proposed by a vision-language-action policy raises its success from 65 to 77 percent.
Relevance: uses a true-simulator ceiling for prediction and a model-size axis. One of the nearest designs to ours.

**Latent Video Prediction for World Modeling: An Evaluation Uncovering Intriguing Favorable Evidence**
Alrasheed, Yazdan Parast, Azam, Bailey, Akhtar. arXiv 2605.15618; NeurIPS 2026 Evaluation and Dataset Track.
Opened: https://arxiv.org/abs/2605.15618 (abstract only).
What it is: four frozen video encoders of matched capacity (V-JEPA 2.1, V-JEPA 2, VideoPrism, VideoMAEv2) tested on five robustness axes, then each paired with an identical predictor and planner in simulated manipulation.
Findings: the latent-prediction encoders degrade more gracefully under corruption and occlusion, and only they reach near-complete task success.
Leaves open (my reading, supported by a search snippet of the paper's own caveat): the public checkpoints differ in data and resolution, so the pretraining objective is not isolated.

**Hidden Failure Modes in Latent World-Model Planning from Offline Data**
Vesessook, Yang. ICML 2026 workshop poster.
Opened: https://icml.cc/virtual/2026/83733 (abstract only).
Finding: scoring a plan at the end of the planning horizon when only a prefix is executed misjudges model quality; scoring at the executed step repairs PushT and TwoRoom. On a deceptive navigation task the best latent objective reaches 26.5 percent and a waypoint interface 78.8 to 92.7 percent.

**Decision-Level Auditing of Latent Robot World Models**
Rana, Udupi, Rana. NeurIPS 2026 workshop poster.
Opened: https://neurips.cc/virtual/2026/165855 (abstract only).
Finding (surprising): on fixed menus of 300 candidate actions from released JEPA-WM and DINO-WM planners on PushT, scoring the simulator-realised endpoints in place of the predicted ones did not reliably improve the chosen action (effect on goal distance −5.30, not significant after correction), although the two selectors disagreed in 337 of 577 cases.

**Prediction Fidelity Is Not Decision Fidelity: A Counterfactual Action-Ranking Diagnostic for Robot World Models**
Liu, Ren, Zhao. NeurIPS 2026 workshop poster.
Opened: https://neurips.cc/virtual/2026/166125 (abstract only).
Finding: in a state-based task with a hidden actuation factor, adding a pairwise ranking loss raises trajectory error by 2.0 percent while improving top-1 action choice by 6.81 points and cutting regret by 23.7 percent; the gain persists at 11.1 times the model capacity.

**Detection Is Free, Diagnosis Is Not: Externally Validated Failure Characterization for Latent World Models**
Wasinger, Götz, Castro. NeurIPS 2026 workshop poster.
Opened: https://neurips.cc/virtual/2026/166027 (abstract only).
Finding: two models with one-step latent error 0.516 and 0.517 both plan at 0.01 success. Frozen linear probes decoded along free rollouts name the failing module; when the probe blames the predictor, fine-tuning the predictor alone recovers 81 to 91 percent of the full fine-tuning gain, and at most 18 percent when it blames the encoder.
Relevance: an encoder-versus-predictor attribution validated by intervention, on one pushing task.

**Stuck in Place: Stall Diagnosis and Remedies for JEPA Planners**
Lee, Lee, Choi. arXiv 2611.25415, 19 November 2026.
Opened: https://arxiv.org/abs/2611.25415 (abstract only).
Finding: with a warm-started gradient planner, at least 96 percent of failures in most settings are stalls (the object stays put while the model predicts progress), with and without distribution shift.

**Does LeWorldModel Preserve Local Action Geometry?**
Vasilev, Nayak. arXiv 2610.31716; NeurIPS 2026 workshop, extended abstract.
Opened: https://arxiv.org/abs/2610.31716 (abstract only).
Finding: the action direction the model is most sensitive to differs from the simulator's by a median of about 36 degrees on Reacher and 42 degrees on Cube; effect on control left open.

**When Latent Linearity Helps: Contact-Aware Evaluation of LeWorldModel Planning**
Zi, Dai, Cheng, Peng, Li. NeurIPS 2026 workshop poster.
Opened: https://neurips.cc/virtual/2026/159691 (abstract only).
Finding: on PushT a direct inverse-dynamics controller reaches 35.5 percent and the best planner configuration 21.5; on Cube no strategy succeeds in 50 episodes despite a good straightness score.

**How Latent Transition Geometry Matters for Planning in World Models**
Zhu, Li, Zhu. arXiv 2611.30064, 23 November 2026.
Opened: https://arxiv.org/abs/2611.30064 (abstract only).
Finding: curvature regularisation helps planning mainly by reducing the non-affine part of the response to actions; shown on LeWM and DINO-WM with five planners. No numbers in the abstract.

**Keeping JEPA World Models Plannable When Little of the Frame Moves**
Strohm, Wagner, Schwab, Huber (Fraunhofer IPA). arXiv 2610.03137, 2 October 2026.
Opened: https://arxiv.org/html/2610.03137 (full text, first part).
Finding: LeWM succeeds on 3 of 1,200 trials of a pushing benchmark with several small objects while reaching 98 percent on PushT; one inverse-dynamics loss on the encoder raises success to 0.348. A frozen DINOv2-small encoder reaches 4.8 percent, 16.3 with the loss. A scripted controller with simulator state (0.82) serves as ceiling. Scaling the encoder to ViT-Small recovers the probes and degrades planning.
Relevance: a frozen versus end-to-end comparison and a state ceiling, on one synthetic benchmark.

**Frozen in a Frame: The Velocity Blind Spot in JEPA World Models**
Zhang and 8 co-authors including Lamb. arXiv 2610.04585, 3 October 2026.
Opened: https://arxiv.org/abs/2610.04585 (abstract only).
Finding: on released checkpoints for PushT, Reacher, Cube and TwoRoom, linear probes for velocity are at or below chance while position probes reach R² about 0.95, because the model sees one frame.

**No Gaussian Required: Contrastive Inverse Dynamics for JEPA World Models**
Boylan, Hokamp. arXiv 2608.17542, 18 August 2026.
Opened: https://arxiv.org/html/2608.17542 (full text).
Findings relevant here: with no regulariser TwoRoom success is 28.0 percent against 85.5 with SIGReg. A variant decodes block orientation better (R² 0.655 against 0.514) and plans worse (62.5 against 86.7 percent). The authors conclude that a probe "is not a substitute for closed-loop planning".

**CF-JEPA: Improving Robustness of JEPA World Models via Controllability Factorization**
Byrd, Wright, Ha. arXiv 2610.00727, 30 September 2026.
Opened: https://arxiv.org/abs/2610.00727 (abstract only).
Claim: JEPA world models are sensitive to visual distractors and collapse under them; no numbers in the abstract.

**Robot World Models Are Not Invariant to How the Actions Are Written**
Karim, Chlon. arXiv 2609.23252, 19 September 2026.
Opened: https://arxiv.org/abs/2609.23252 (abstract only).
Finding: writing the same commanded trajectory as absolute targets instead of deltas drops goal-conditioned action selection from 53 to 15 percent, although the two encodings reconstruct each other with R² 0.996.

### 1C. Causal and interventional evaluation

**The Intervention Gap in Latent World Models**
Vakalis (Mila). arXiv 2608.29998, 30 August 2026.
Opened: https://arxiv.org/html/2608.29998 (full text) and abstract.
What it is: a measurement protocol that checks, in order, whether the latent state captures a task quantity, whether the real effect of an action on that quantity is decodable, and whether the model's imagined rollout moves the quantity as the matched real intervention does. The environment's response is defined with the do-operator.
Setup: three LeWM checkpoints, five seeds of a frozen-DINOv2 JEPA, five released TD-MPC2 sizes, four DreamerV3 checkpoints (representation only); DeepMind Control cheetah and finger-spin; 5-step horizon.
Findings: (1) Across TD-MPC2 sizes, return falls as the error in imagined action effects grows (rank correlation −0.90 over five dependent checkpoints) while reward-prediction error stays flat. (2) Surprising: LeWM, trained without task signal, has about 0.46 of TD-MPC2's operator error. (3) Surprising: on cheetah, LeWM's imagined 5-step effects are worse than predicting no effect (R² between −6.3 and −3.4), by rotating the direction and over-scaling it 1.7 to 2.6 times, not by collapse.
Leaves open (stated): two tasks; no planning-return result; no cross-family ranking; no treatment of confounding by the behaviour policy; DINO-WM and V-JEPA 2-AC not tested.
Relevance: the direct precedent for our causal lens. The title phrase "intervention gap" is taken.

**WhatIf: Counterfactual World Models over Action-Grounded Causal Graphs for Robotic Manipulation**
Yang, Sun, Zhao. arXiv 2611.33745, 25 November 2026.
Opened: https://arxiv.org/abs/2611.33745 (abstract only).
What it is: a method paper. The abstract says it establishes "when observational transitions identify interventional dynamics" and evaluates with paired simulator interventions. No simulator names or numbers in the abstract.
Relevance: the identification conditions overlap with the formal part of our lens; needs a full read.

**Learning Counterfactual World Models for Embodied Reasoning under Partial Observability**
Zhou, Zhang. arXiv 2609.05834; NeurIPS 2026 workshop.
Opened: https://arxiv.org/abs/2609.05834 (abstract only).
Finding: names "counterfactual collapse" (plausible futures that do not tell apart actions with different consequences) and a separability metric that correlates with planning success at r of 0.94 or more across five baseline classes, on three small tasks.

**MiraBench: Evaluating Action-Conditioned Reliability in Robotic World Models**
Yang and 9 co-authors. arXiv 2605.29360, 28 May 2026.
Opened: https://arxiv.org/html/2605.29360 (full text, first part) and abstract.
What it is: a three-level benchmark for video world models: physical plausibility, following the commanded action, and "optimism bias" (predicting success under an action that should fail). Failure actions are built by perturbing a successful action (weak grip, early release and four more families) with the scene held fixed. Twelve model configurations, over 16,000 human judgments.
Findings: visual fidelity is a poor proxy for action fidelity; optimism bias is pervasive. Surprising: within one model family, going from 2 to 14 billion parameters lowers the share of failures correctly preserved from 48.7 to 12.8.
Leaves open: tabletop, short horizon; how the true outcome of the perturbed action is established was not seen in the part read.
Relevance: the generative-side counterpart of "interventional error is worse than observational error", stated without causal formalism.

**Do Robotic World Models Really Follow Actions? (WorldEcho benchmark, WorldSync method)**
Chen and 13 co-authors. arXiv 2608.24885, 25 August 2026.
Opened: https://arxiv.org/abs/2608.24885 (abstract only).
Finding: models trained on expert demonstrations follow demonstrated actions and fail on off-expert trajectories. No numbers in the abstract.

**DreamTrue: Action-Faithful Robot World Model with Counterfactual Post-Training**
Li and 8 co-authors. arXiv 2610.12468, October 2026.
Opened: https://arxiv.org/abs/2610.12468 (abstract only).
Finding: post-training on modified (counterfactual) action trajectories lowers the human-judged interaction defect rate from 48.12 to 6.25 percent.

**FACT: Failure-Aware Causal Training for World-Action Models**
Peng, Liang, Yan, Hansen, Wang. arXiv 2608.10232, August 2026.
Opened: https://arxiv.org/abs/2608.10232 (abstract only).
Claim: world models trained mostly on successful demonstrations have little reason to predict what bad actions cause; adding failure rollouts reduces "success-biased future hallucination". "Causal" here means conditioning on the executed action.

**CST-WM: A Causally Structured World Model for Embodied Visual Tracking**
Hu, Yuan, Liang, Fang. arXiv 2609.06302, September 2026.
Opened: https://arxiv.org/abs/2609.06302 (abstract only).
Claim: in logged tracking data the behaviour policy's actions correlate with the target's position, so a predictor copies the action into the predicted target ("causal hallucination") and ranks actions for the wrong reason. This is the clearest statement found of confounding of action effects in demonstration data, in a tracking task, not manipulation.

**CRONOS: Benchmarking Counterfactual Physical Consistency in Video Models**
Begiristain, Dünkel, Kortylewski. arXiv 2605.23699, May 2026.
Opened: https://arxiv.org/abs/2605.23699 (abstract only).
What it is: a rendered benchmark that changes viewpoint, scene, object category and appearance while holding the physical event fixed. Finding: prediction quality for the same event depends on appearance and above all on viewpoint. Interventions are on the scene, not on actions.

**Theory and older anchors for the causal lens**

- **Robust agents learn causal world models.** Richens, Everitt. ICLR 2024 oral. https://arxiv.org/abs/2402.10877 (abstract only). An agent that keeps regret bounded across a large set of distribution shifts must have learned an approximate causal model of the data-generating process.
- **General agents contain world models.** Richens, Abel, Bellot, Everitt. ICML 2025. https://arxiv.org/abs/2506.01622 (abstract only). An agent that generalises to multi-step goal-directed tasks must have learned a predictive model, extractable from its policy.
- **Evaluating the World Model Implicit in a Generative Model.** Vafa, Chen, Rambachan, Kleinberg, Mullainathan. arXiv 2406.03689, 2024. https://arxiv.org/abs/2406.03689 (abstract only). Models that pass standard diagnostics have incoherent implicit world models under metrics built on the Myhill-Nerode theorem (games, logic puzzles, navigation).
- **What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models.** Vafa, Chang, Rambachan, Mullainathan. ICML 2025. https://arxiv.org/abs/2507.06952 (abstract only). A model trained on orbital trajectories fails to apply Newtonian mechanics when adapted to new physics tasks.
- **Shaking the foundations: delusions in sequence models for interaction and control.** Ortega et al. (DeepMind), 2021. https://arxiv.org/abs/2110.10819 (abstract only). A sequence model that treats its own actions as observations draws wrong inferences; actions must be treated as interventions.
- **Causal Confusion in Imitation Learning.** de Haan, Jayaraman, Levine. NeurIPS 2019. https://arxiv.org/abs/1905.11979 (abstract only). Behavioural cloning can learn the wrong cause of the expert's action, so more input information can hurt.
- **Causally Correct Partial Models for Reinforcement Learning.** Rezende et al., 2020. https://arxiv.org/abs/2002.02836 (abstract only). Models that predict only part of the observation are confounded by what they do not model, which corrupts planning.
- **Why Online Reinforcement Learning is Causal.** Schulte, Poupart, 2024. https://arxiv.org/abs/2403.04221 (abstract only). Conditional probabilities learned from one's own exploration are causal because nothing hidden drives both the action and the outcome; offline learning from others' data is where confounding enters. This is the cleanest citation for "observational versus interventional" in our setting.
- **Objective Mismatch in Model-based Reinforcement Learning.** Lambert, Amos, Yadan, Calandra. L4DC 2020. https://arxiv.org/abs/2002.04523 (abstract only). One-step likelihood is not always correlated with control performance. The 2026 "prediction is a poor proxy" papers rediscover this for JEPA models.
- **The Essential Role of Causality in Foundation World Models for Embodied AI.** Gupta et al., 2024. https://arxiv.org/abs/2402.06665 (abstract only). Position paper.
- **When Do Causal World Models Help Modular LLM Agents.** Song, Cai. arXiv 2610.00012, 2026. https://arxiv.org/abs/2610.00012 (abstract only). Outside robotics; argues a model fit to observational trajectories carries an irreducible error at intervention time.

### 1D. Generative and video world models judged by embodied usefulness

**World-in-World: World Models in a Closed-Loop World**
Zhang and 16 co-authors (JHU, PKU, Princeton, MIT, Harvard). arXiv 2510.18135, October 2025; ICLR 2026 oral per search listing.
Opened: https://arxiv.org/html/2510.18135v1 (full text, first part).
What it is: a platform that puts video and image generators inside one propose, simulate, revise planning loop on four embodied tasks (active recognition, image-goal navigation, embodied question answering, manipulation in RLBench).
Findings: (1) visual quality does not predict task success; how reliably the model responds to low-level controls does. (2) Post-training on action-observation data helps more than a better pretrained generator. (3) More world-model calls per episode help (53.4 to 61.0 percent on recognition). Manipulation gains are small: best post-trained model 46.5 percent against 44.5 for the language-model baseline.
Leaves open: no JEPA-style model; success depends on the proposal and revision policies.

**WorldArena: A Unified Benchmark for Evaluating Perception and Functional Utility of Embodied World Models**
Shang and 20 co-authors (Tsinghua and others). arXiv 2602.08971, February 2026.
Opened: https://arxiv.org/html/2602.08971 (full text, first part).
What it is: 14 video world models scored on 16 video-quality metrics and on three uses: generating training data, evaluating policies, planning actions (bimanual manipulation, RoboTwin 2.0).
Findings: a combined quality score correlates 0.83 with human judgment, 0.60 with usefulness as a data generator and 0.36 with action planning. As planners the models reach 10 to 21 percent where a trained policy reaches 66 to 77.
Follow-up: **WorldArena 2.0**, arXiv 2605.17912, https://arxiv.org/abs/2605.17912 (abstract only), adds touch, use as a reinforcement-learning environment, and real robots; no results in the abstract.

**WorldOracle: Benchmarking Action-Conditioned World Models against Real-World Executions**
Duan and 15 co-authors (AgiBot, NVIDIA, Princeton, UT Austin, Toronto). arXiv 2610.18826, version 5 of 15 November 2026.
Opened: https://arxiv.org/html/2610.18826 (full text, first part).
What it is: seven action-conditioned video models replay recorded real action trajectories open loop from the paired first frame, on two robots and human hands, with two-minute episodes of which about 40 percent of segments are failures.
Findings: scores halve over long horizons (for example 50.6 to 27.1); following the arm is far easier than predicting the object (78.8 against 29.1 for one model); action alignment and physical correctness come apart.
Leaves open: the test actions were recorded, so the test is observational in our sense; the authors do not say how far they lie from each model's training data.

**WorldGym: World Model as An Environment for Policy Evaluation**
Quevedo, Sharma, Sun, Suryavanshi, Liang, Yang. arXiv 2506.00613, version 3 September 2025; ICLR 2026 poster per search listing.
Opened: https://arxiv.org/html/2506.00613v3 (full text).
What it is: robot policies are rolled out inside an action-conditioned video model and a vision-language model judges success.
Findings: per-task correlation with real success 0.78 over three policies and 17 tasks; ranking preserved. Action control is checked only by qualitative one-dimension sweeps.

**WorldEval: World Model as Real-World Robot Policies Evaluator.** Li, Zhu, Wen, Shen, Xu. arXiv 2505.19017. https://arxiv.org/abs/2505.19017 (abstract only). Same idea with latent actions; claims strong correlation with real performance, no numbers in the abstract.

**Evaluating Gemini Robotics Policies in a Veo World Simulator.** Gemini Robotics Team. arXiv 2512.10675. https://arxiv.org/abs/2512.10675 (abstract only). A fine-tuned Veo model predicts the relative performance of eight policy checkpoints, validated with over 1,600 real trials, including out-of-distribution scenes and safety red-teaming.

**Ctrl-World: A Controllable Generative World Model for Robot Manipulation.** Guo, Shi, Chen, Finn. arXiv 2510.10125; ICLR 2026 per search listing. https://arxiv.org/abs/2510.10125 (abstract only). Ranks policies without real rollouts; fine-tuning on imagined successes improves policy success by 44.7 percent.

**EWMBench: Evaluating Scene, Motion, and Semantic Quality in Embodied World Models.** Yue and 7 co-authors (AgiBot). arXiv 2505.09694. https://arxiv.org/abs/2505.09694 (abstract only). Scores generated robot videos on scene consistency, motion correctness and semantic alignment; no numbers in the abstract.

**WorldModelBench: Judging Video Generation Models As World Models.** Li, Fang and 11 co-authors. arXiv 2502.20694; NeurIPS 2025 per search listing. https://arxiv.org/abs/2502.20694 (abstract only). 67,000 human labels for 14 models on instruction following and physics adherence, and a 2-billion-parameter judge trained on them.

**WorldScore: A Unified Evaluation Benchmark for World Generation.** Duan, Yu, Chen, Fei-Fei, Wu. ICCV 2025. https://arxiv.org/abs/2504.00983 (abstract only). 3,000 examples, 19 models, scored on controllability, quality, dynamics. About scene generation along camera paths, not control.

**1X World Model Challenge.** Technical report of the winning team: Mereu and 8 co-authors, arXiv 2510.07092. https://arxiv.org/abs/2510.07092 (abstract only). Two tracks on real humanoid data: predict a future frame (scored by PSNR, winner 23.0 dB) and predict future discrete tokens (scored by cross-entropy). Both are prediction scores on the data's own actions. The official challenge page was not opened.

**Dreamer 4: Training Agents Inside of Scalable World Models.** Hafner, Yan, Lillicrap. arXiv 2509.24527, September 2025. https://arxiv.org/abs/2509.24527 (abstract only). First agent to obtain diamonds in Minecraft from offline data alone, by reinforcement learning inside the world model. Not an evaluation paper; relevant as the strongest reconstruction-side system.

**Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models.** Nilaksh, Jha, Zholus, Chandar. arXiv 2605.06388, May 2026. https://arxiv.org/abs/2605.06388 (abstract only). Six latent spaces for diffusion world models under one protocol on BridgeV2: reconstruction encoders win on pixels, semantic encoders (V-JEPA 2.1 best) win on planning and policy performance.

**Video World Models Need Predictable Latents.** Scardecchia, Yang. arXiv 2610.34663, October 2026. https://arxiv.org/abs/2610.34663 (abstract only). At equal training budget, shaping the latent space for temporal predictability gives 15 to 24 percent lower pixel errors and better agreement with real policy evaluation.

### 1E. Physical understanding

**Do generative video models understand physical principles? (Physics-IQ).** Motamed, Culp, Swersky, Jaini, Geirhos. arXiv 2501.09038; WACV 2026 per search listing. https://arxiv.org/abs/2501.09038 (abstract only). Video continuations by Sora, Runway, Pika, Lumiere, Stable Video Diffusion and VideoPoet: physical understanding is severely limited and unrelated to visual realism.

**How Far is Video Generation from World Model: A Physical Law Perspective.** Kang, Yue and co-authors. ICML 2025. https://arxiv.org/abs/2411.02385 (abstract only). Diffusion video models trained on 2D simulated mechanics: near-perfect in distribution, failure out of distribution, scaling does not fix it; the model copies the nearest training case with priority colour, size, velocity, shape.
Relevance: the title pattern ("How far is X from Y") and the in-distribution versus out-of-distribution design are a model for our observational versus interventional split.

**Intuitive physics understanding emerges from self-supervised pretraining on natural videos.** Garrido and co-authors (Meta). arXiv 2502.11831, February 2025. https://arxiv.org/html/2502.11831v1 (full text). V-JEPA's prediction surprise separates possible from impossible videos: 98 percent on IntPhys, 66 on GRASP, 62 on InfLevel. Control: randomly initialised V-JEPA networks are near chance (about 51 to 54 percent), as are a pixel-prediction model and two multimodal language models. Solidity and collision remain near chance.
Relevance: uses the untrained network as floor, as we plan to.

**IntPhys 2.** Bordes, Garrido, Kao, Williams, Rabbat, Dupoux. arXiv 2506.09849. https://arxiv.org/abs/2506.09849 (abstract only). Harder scenes: most models at chance, humans near perfect.

**How Do Video Foundation Models Encode Intuitive Physics? Probing Across Pretraining Paradigms.** Punzo and 5 co-authors. arXiv 2606.09646; NeurIPS 2026 workshop. https://arxiv.org/abs/2606.09646 (abstract only). What is decodable depends more on the benchmark and on the readout (linear, MLP, attentive) than on the pretraining objective or model size. Supports treating readout size as an axis.

**The Flip Test: Video World Models Fail to Learn the World State.** Luo and 12 co-authors (Google DeepMind, UT Austin, Berkeley). arXiv 2611.19822, 15 November 2026. https://arxiv.org/html/2611.19822 (full text, first part). Pairs of nearly identical first frames on opposite sides of a physical boundary. Surprising: the best of 11 video models gets both outcomes right in 18.3 percent of pairs, below the 25 percent of guessing; telling the model the outcome raises it to 73.7. No action conditioning.

Not opened, leads only: PhyGround (arXiv 2605.10806), World Models' Last Exam in Physics (2610.08791), Interpreting Physics in Video World Models (2602.07050), Benchmarking World-Model Learning / WorldTest and AutumnBench (2510.19788, ICML 2026), From Generation to Simulation (2608.23070, a 200-paper survey).

---

## 2. Has anyone already done this?

### (a) Component-by-component ablation of JEPA world models, across compute or scale: PARTLY

The pieces exist in separate papers, each on its own tasks and code:

- Planner, rollout training, predictor size, frozen encoder family, data fraction: Terver et al. Always a frozen pretrained encoder, so no anti-collapse term at all.
- Anti-collapse terms in end-to-end training (stop-gradient, VICReg, SIGReg, variance floor): Ren et al., as motivation for their method. Moving-average teacher not run.
- Loss-term removal inside one recipe: PLDM (variance, covariance, time-similarity, inverse dynamics); LeWM (regulariser weight, predictor size, dropout, decoder loss, planner); Boylan and Hokamp (no regulariser versus SIGReg versus inverse dynamics).
- Frozen pretrained encoder versus end-to-end: Strohm et al., one synthetic benchmark.
- Compute and model size: RoboJEPA (predictor only, frozen encoder); Alrasheed et al. (81 times larger predictor, no gain in plannable range).
- Training length: Cheung and He (known).

Not found: one study that crosses anti-collapse term, frozen versus end-to-end, predictor size, teacher forcing versus rollout, and planner under a common protocol, at more than one compute scale. Closest paper: Terver et al.

### (b) Separating representation, prediction and planning with controls: PARTLY

Oracle substitution on fixed checkpoints is well covered in 2026: Min et al. (five model families), Haoran Li (known), Jia et al. (search versus scoring), Singh (predictor versus cost), Wasinger et al. (encoder versus predictor, validated by fine-tuning), Rana et al. and Zhang and Li (predicted versus realised endpoints), Alrasheed et al. (real simulator in place of the predictor).

Controls of the kind we plan appear only in isolated places: an untrained encoder in one experiment of Ren et al. and in Garrido et al.; a scripted state-based controller as ceiling in Strohm et al.; linear versus MLP probes in LeWM and Punzo et al.

Not found: a floor from a randomly initialised model and a ceiling from true state applied to every stage (content, geometry, forecast, policy readout, planning), a deliberately small readout as a control, or any of this followed along training length, model size and data. Closest paper: Min et al.

### (c) Matched head-to-head of JEPA-style and reconstruction-based world models for planning: NOT FOUND as a matched study; PARTLY as unmatched or adjacent comparisons

- Unmatched: DINO-WM Table 1 (reward stripped from DreamerV3, IRIS, TD-MPC2; budgets not reported; DreamerV3 matches or beats DINO-WM on two of the four success-rate tasks); V-JEPA 2-AC versus Cosmos (different data and sample budgets); PLDM appendix (not read).
- One-switch ablations inside a JEPA model: adding a decoder loss lowers PushT success in DINO-WM (0.92 to 0.80) and LeWM (96 to 86). One task each.
- Diagnostics that include a reconstruction model without ranking it: Min et al. (DreamerV3); Vakalis (TD-MPC2, DreamerV3).
- Matched on the encoder or latent space, not on the world-model objective: Alrasheed et al. (four frozen encoders, identical predictor and planner); Nilaksh et al. (six latent spaces for diffusion world models); Scardecchia and Yang (equal budget).
- Toy or non-planning: Potapov et al. (arXiv 2603.14131, abstract only: on a linear system the autoencoder's weakness comes from objective asymmetries and a gated predictive autoencoder matches JEPA); Dreamer-CDP (arXiv 2603.07083, abstract only: a reconstruction-free Dreamer matches Dreamer on Crafter).

Not found: same data, same compute, same planner, same tasks, with the training objective as the only difference. Closest paper: Min et al. for breadth of families; DINO-WM for the claim everyone cites.

### (d) Evaluation from a causal viewpoint: PARTLY, and moving quickly

- Observational versus interventional prediction error on the same latent model: Vakalis measures imagined against matched real interventions with a do-operator definition, on two tasks, without a planning outcome. Min et al. and Liu et al. branch counterfactual actions from identical simulator states and score the ranking. Terver et al. only remark that planners sample actions outside the data.
- Confounding of action effects in demonstration data: stated explicitly by CST-WM (tracking) and as "success prior" or "success bias" by MiraBench, FACT, DreamTrue and WorldEcho (manipulation video models). WhatIf claims identification conditions (abstract only). No paper found measures the size of this confounding in standard manipulation datasets and connects it to planning with a JEPA model.
- Counterfactual action tests in a simulator: MiraBench (perturbed failure actions), WorldEcho (off-expert actions), Zhou and Zhang (separability), Vasilev and Nayak (local action sensitivity against the simulator).
- "Does the model capture the causal effect of actions" as theory: Richens and Everitt; Ortega et al.; Rezende et al.; Schulte and Poupart.

Not found: one study that, for the same models, reports error on the data's own action sequences beside error on randomised or planner-chosen actions from the same states, across JEPA and reconstruction families, across scale, and ties the gap to planning success. Closest paper: Vakalis.

---

## 3. Analysis papers whose framing worked

Abstracts opened for all ten. The "why it worked" lines are my reading.

1. **Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations** (Locatello et al., ICML 2019). https://arxiv.org/abs/1811.12359. An impossibility argument plus 12,000 trained models. It worked because it named one assumption the field held and tested it at a scale nobody could wave away.
2. **Sanity Checks for Saliency Maps** (Adebayo et al., 2018). https://arxiv.org/abs/1810.03292. Shows some saliency methods give the same output whatever the model or data. It worked because the test is one sentence long: if randomising the model does not change the answer, the answer is not about the model. Our random-initialisation floor is the same move.
3. **Deep Reinforcement Learning that Matters** (Henderson et al., AAAI 2018). https://arxiv.org/abs/1709.06560. Reported gains vanish under seeds and implementation changes. It worked because the title states a stake and the fix (reporting standards) is cheap to adopt.
4. **What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study** (Andrychowicz et al., 2020). https://arxiv.org/abs/2006.05990. More than 50 design choices in one codebase, 250,000 agents. It worked because one framework removed the "different code" excuse.
5. **What Matters in Learning from Offline Human Demonstrations for Robot Manipulation** (Mandlekar et al., CoRL 2021 oral). https://arxiv.org/abs/2108.03298. Six algorithms, eight tasks, data of varying quality, released as a benchmark. It worked because the study and the reusable artifact were the same thing.
6. **A Metric Learning Reality Check** (Musgrave et al., 2020). https://arxiv.org/abs/2003.08505. Four years of reported gains are "marginal at best" under fair methodology.
7. **In Search of Lost Domain Generalization** (Gulrajani, Lopez-Paz, 2020). https://arxiv.org/abs/2007.01434. A carefully tuned plain baseline matches every proposed method; released as a testbed. It worked because a strong simple reference made every later claim measurable.
8. **Deep Reinforcement Learning at the Edge of the Statistical Precipice** (Agarwal et al., NeurIPS 2021 outstanding paper). https://arxiv.org/abs/2108.13264. Point estimates over a few runs mislead; ships a protocol and a library.
9. **Designing and Interpreting Probes with Control Tasks** (Hewitt, Liang, EMNLP 2019). https://arxiv.org/abs/1909.03368. A probe must score high on the real task and low on a random-label task. The direct model for our small-readout control.
10. **Objective Mismatch in Model-based Reinforcement Learning** (Lambert et al., 2020). https://arxiv.org/abs/2002.04523. Named a phenomenon in two words, and the name carried the paper.

Title patterns already in use in our area: "What Drives Success in..." (Terver et al.), "How Far is X from Y" (Kang et al.), "Do X really...?" (Zhang and Li; Chen et al.), "X Is Not Y" (Liu et al.), "The Intervention Gap" (Vakalis), "The Planning Limits of..." (Alrasheed et al.).

---

## 4. The five closest competitors, ranked

1. **Terver et al., "What Drives Success in Physical Planning with JEPA World Models?"** The established large study, from the group that owns the models. Differences: it tunes choices on frozen pretrained encoders toward a better model; we would explain existing models, include end-to-end and reconstruction families, bracket every number between a random floor and a true-state ceiling, and separate representation, forecast, policy readout and search.
2. **Min et al., "When Low Prediction Error Misleads Planning" (2610.05550).** Five model families including DreamerV3, four tasks, oracle repairs, a preregistered replication. Differences: fixed final checkpoints, so nothing along training length, size or data; no analysis of what the state contains or of readouts; no robustness; simulator toy tasks only.
3. **Vakalis, "The Intervention Gap in Latent World Models" (2608.29998).** Owns the interventional framing with a formal definition and a staged audit. Differences: two tasks, single author, no planning outcome, no confounding analysis, no contrast between error on the data's actions and error on other actions across scale.
4. **Alrasheed et al., "The Planning Limits of Latent World Models" (2609.39235) with its companion NeurIPS 2026 evaluation paper (2605.15618).** Five frozen backbones, a true-simulator ceiling for prediction, an 81-fold predictor size axis, robustness axes. Differences: frozen encoders only, no end-to-end JEPA and no reconstruction world model, one question (how far ahead), abstract-level knowledge only on our side.
5. **Jia et al., "Search or Scoring?" (2611.25347),** standing for the cluster of action-ranking diagnostics (Zhang and Li, Wang et al., Cheung and He, Haoran Li, Rana et al., Liu et al., Singh). Differences: each isolates one failure point on released checkpoints; none varies scale or compares families under matched budgets.

Next tier: RoboJEPA (takes the compute axis for one family, and asserts that rollout error predicts planning, which the cluster above disputes); Ren et al. (content, geometry and planning measured together, as motivation for a method); MiraBench (the same question for video models); stable-worldmodel (the infrastructure and a first robustness number).

My reading of the gap: the combination that remains open is (i) scale axes, (ii) floor and ceiling at every stage, (iii) JEPA and reconstruction under one matched protocol, (iv) observational and interventional error measured side by side. Any single one of these has a 2026 precedent.

---

## 5. Not verified

- Attention or citation counts. "Most visible" here means found by several independent searches or accepted at a main venue; no counts were checked.
- Venues taken from search listings and not from an opened page: PLDM (NeurIPS 2025), LeWM (NeurIPS 2026), World-in-World (ICLR 2026 oral), WorldGym and Ctrl-World (ICLR 2026), WorldModelBench (NeurIPS 2025), Physics-IQ (WACV 2026), Causal-JEPA (ICML 2026).
- Papers read only in their first part: the appendices of RoboJEPA (including the correlation between imagination error and planning, and its note on instability at scale), Ren et al., Min et al. (including whether a random-encoder control exists), WorldOracle, MiraBench (how true outcomes of perturbed actions are established), World-in-World, WorldArena, V-JEPA 2, PLDM (the DreamerV3 appendix), the Flip Test.
- Abstract-only papers whose numbers or methods could not be checked: everything tagged so above, most importantly Alrasheed et al. (both), Jia et al., WhatIf, WorldEcho, Wasinger et al.
- Not opened at all: Causal-JEPA; PhyGround; World Models' Last Exam in Physics; Interpreting Physics in Video World Models; WorldTest; From Generation to Simulation; dWorldEval (arXiv 2604.22152); "World Model for Robot Learning: A Comprehensive Survey" (arXiv 2605.00080, which a snippet says describes a "causal misalignment" of predictions with actions); "Causal World Modeling for Robot Control" (arXiv 2601.21998, RSS 2026; "causal" there means autoregressive); ShiftWM-Bench (arXiv 2612.01237); the official 1X challenge page.
- The six items we already knew were not re-read. Their titles and authors, where a search returned them, match our notes.
- Every paper named in the request was found: the candidates for question 1, the five starting points for question 2(d), and the models named in the context (including arXiv 2610.10515 and 2611.35007, both confirmed on their abstract pages).
- Internal inconsistency noticed in a source: MiraBench reports an optimism-bias rate of 62.1 percent for one model in its motivating study and 35.7 in its table.
- Many 2026 identifiers are for workshop papers or single-version preprints with small experiments (one environment, one to three seeds). Their findings are consistent with each other but not independently replicated.
