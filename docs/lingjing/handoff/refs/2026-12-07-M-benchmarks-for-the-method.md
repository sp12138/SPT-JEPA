Date 2026-12-07. Produced by a background agent for the method-design session. How facts were read: 21 papers from their arXiv LaTeX source, downloaded and opened as text (LeWorldModel 2603.19312, DINO-WM 2411.04983, JEPA-WMs 2512.24497, OGBench 2410.20092, TPC 2106.07156, Denoised MDPs 2206.15477, Distracting Control Suite 2101.02722, SODA / DMControl-GB 2011.13389, ACRO 2211.00164, LIBERO-Plus 2510.13626, R2-Dreamer 2603.18202, CF-JEPA 2610.00727, ShiftWM-Bench 2612.01237, the small-object pushing paper 2610.03137, Sensorimotor World Models 2606.20104, Flow-JEPA 2608.29029, "World Models with Configurable Perception" 2610.27914, Sobal et al. 2211.10831, ICM 1705.05363, Episodic Curiosity 1810.02274, AC-State 2207.08229), each searched by keyword and read around the hits, not line by line; 9 pages through a fetch tool that returns a small model's extraction of the page (GitHub pages of stable-worldmodel, OGBench, PLDM, R2-Dreamer; arXiv abstract pages of 2603.14131 and 2605.21800; the LeWorldModel HTML, first 100,000 characters; two abstract pages that gave nothing beyond the abstract); 4 web searches. 34 lookups in total. Nothing was run.

# M. Benchmarks for developing and presenting the method

Marks on every fact:

- (read): seen in the source text or on the page in this session.
- (snippet): from a search-result summary; the page was not opened.
- (note A), (note H), (note I), (note J): carried from the project's literature notes of 2026-12-03 and 2026-12-06 in this folder. (note handoff): from `docs/lingjing/handoff/2026-12-06-arms-00-common-foundation-and-test-bench.md`.
- (memory): not seen in this session. Treat as a lead.
- (computed): my arithmetic on read numbers, inputs given.
- "My reading" marks a judgment.

Terms. Frame-specific noise: distraction that is drawn again, independently, in every frame, so the past says nothing about it. Predictable distraction: a background video, an object moving at constant velocity, a smooth random walk, anything fixed within an episode. By the project's theory the objective removes the first kind and keeps the second, so only the first kind tests claim 1. The four claims are numbered as in the task: (1) frame-specific noise is excluded and the true state kept, (2) what is kept does not depend on the size of the representation, (3) each variant and reconstruction is favoured in a different data regime, (4) a published method converted to the objective beats its unmodified self.

## Bottom line

1. Primary suite: the four offline, reward-free, goal-image planning tasks of the public JEPA baseline LeWorldModel, as packaged in the stable-worldmodel library: TwoRoom, PushT, Reacher, OGBench Cube. Six 2026 papers besides LeWorldModel report on this exact set with the same data and planner (four read here, two per note A), and two more on parts of it, so published numbers can be quoted beside ours.
2. Order inside the suite (my reading): develop on TwoRoom and PushT together, present all four. TwoRoom costs between a quarter and two fifths of PushT per epoch, depending on which published frame count for PushT is right (computed), and is where the baseline is weakest (87 against 97 to 100 for its competitors, read), which its authors attribute to the Gaussian regulariser in a representation larger than the content: that is claim 2. PushT is at 96 on clean frames, so it can show a difference only under noise.
3. Robustness test: keep the plans' `dot` and `flicker` overlays, on training frames and redrawn at planning time on frames and goal image, on all four tasks. Add a patch showing a different CIFAR-10 image in every frame (the "changing structured noise" of Sobal et al. 2022 and the per-step random background of TPC) as the high-entropy case, and the same patch held fixed within an episode or moving at constant velocity as the predictable control.
4. No benchmark found in the JEPA planning literature trains with distraction redrawn in every frame. The 2026 robustness variants of this suite use moving rectangles (CF-JEPA), replayed moving objects (ConfigWM) or Gaussian patches at test time only (Flow-JEPA) (read). By the theory the first two are content to keep, so the method is not predicted to win there; the predictable control of item 3 is how to say so with data.
5. Conversion for the two decoder-free variants: LeWorldModel converted to the objective against unmodified LeWorldModel on its own four tasks (MIT code, released data and checkpoints, hours per run). Published room on clean frames: TwoRoom 87, Cube 74, Reacher 86; none on PushT.
6. Conversion for the generative variant: DreamerV3 in the R2-Dreamer PyTorch codebase (MIT) on DeepMind Control from pixels and on DMC-Subtle, five control tasks whose task-relevant objects are shrunk to a few pixels. One run of 1M steps took 7.0 hours on one RTX 3080 Ti (read). This is reward-driven RL, which the plans do not use, so it needs the project lead's word.
7. Small-object regime of claim 3: DMC-Subtle (released, reward-driven), or Reacher inside the suite (a thin arm). The offline small-object pushing benchmark SLIM fits the protocol better, but no code link is in its source.
8. Drop as tests of claim 1: DeepMind Control with video backgrounds, the Distracting Control Suite, DMControl-GB, the Denoised MDPs variants, the offline exogenous-information datasets, LIBERO-Plus "sensor noise". Each is a video, a smooth random walk, a per-episode change or a fixed blur (read). Keep at most one as a predictable contrast.
9. Drop for method development: rope and granular tasks, the JEPA-WMs recipe on PushT (about 1,280 H100 GPU-hours per run, computed), RoboCasa, CALVIN, DROID offline scores. Atari 100k and Crafter only if the generative variant needs the standard DreamerV3 table.

## 1. Candidates

### 1.1 The LeWorldModel four-task suite on stable-worldmodel (recommended primary)

What it is. Four tasks with offline pixel data and no reward. A model is trained on the data, then plans toward a goal image with the cross-entropy method (CEM). TwoRoom: a dot crosses a door between two rooms. PushT: a dot pushes a T-shaped block to a target pose. Reacher: the two-joint arm of the DeepMind Control Suite must match a target joint configuration. OGBench Cube: a simulated arm moves one cube to a target (read, LeWorldModel appendix).

Data (read, LeWorldModel appendix; frame counts from CF-JEPA):

| Task | Data | Frames |
|---|---|---|
| TwoRoom | 10,000 episodes, average 92 steps, noisy scripted policy | 920,000 |
| PushT | 20,000 expert episodes, average 196 steps, the DINO-WM dataset | about 3.9M (computed); CF-JEPA says 2.3M in 18,000 episodes |
| OGBench Cube | 10,000 episodes of 200 steps, the benchmark's scripted collector | 2,000,000 |
| Reacher | 10,000 episodes of 200 steps, a Soft Actor-Critic policy | 2,000,000 |

Protocol (read). Frames 224 x 224. Model about 15M parameters (ViT-Tiny encoder about 5M, predictor about 10M), 10 epochs, batch 128. Start state sampled from a dataset trajectory, goal 25 steps later in the same trajectory, budget 50 steps. CEM with 300 candidates, 30 iterations on PushT and 10 elsewhere, 30 elites, horizon 5 with frame skip 5. Success over 50 trajectories; three training seeds in the LeWorldModel seed table, five in Sensorimotor World Models.

Published numbers, percent success on clean frames:

| Method | TwoRoom / Reacher / PushT / Cube | Source |
|---|---|---|
| PLDM | 97 / 78 / 78 / 65 | Flow-JEPA table, "taken from" the LeWorldModel paper (read) |
| DINO-WM | 100 / 79 / 74 / 86 | same (read) |
| LeWorldModel | 87 / 86 / 96 / 74 | same, and CF-JEPA's table agrees (read) |
| Flow-JEPA | 100 / 90 / 96 / 82 | its own table (read) |
| Sensorimotor World Model (inverse dynamics in place of the Gaussian regulariser) | 99 / 66 / 83 / 84 | as quoted by CF-JEPA (read) |
| CF-JEPA | 95 / 61 / 78 / 81 | its own table, three seeds (read) |

Other numbers on these tasks. LeWorldModel's seed table on PushT: DINO-WM 92.0 +/- 1.63, PLDM 78.0 +/- 5.0, LeWorldModel 96.0 +/- 2.83 (read); my reading is that 92 is DINO-WM with proprioception and 74 without. Content-geometry paper (Ren et al.), stop-gradient / variance floor / variance floor with slowness: Cube 80.4 / 76.9 / 89.1, PushT 44.0 / 75.0 / 87.3 (note A). ShiftWM-Bench reproduced static Cube at 68 percent over 50 episodes with the released checkpoint (read). The small-object paper reports 98 percent for plain LeWorldModel on PushT (read).

Who uses it. Sensorimotor World Models 2606.20104, Flow-JEPA 2608.29029, CF-JEPA 2610.00727, ShiftWM-Bench 2612.01237 (all four tasks, read); ConfigWM 2610.27914 (three of them, read); the diagnostics of Min et al. 2610.05550 and the velocity paper 2610.04585 (all four, note A); Ren et al. 2611.35007 (PushT, Cube, a maze; note A). LeWorldModel is listed as a NeurIPS 2026 poster (snippet).

Kind. Offline, reward-free, goal-image planning. This is the plans' current protocol.

Frame-specific noise. None natively. An overlay is an image operation on stored frames in the loader and on rendered frames and the goal image at planning time; the plans already specify `dot` and `flicker` this way (note handoff). The 2026 variants in 1.12 show the community accepts overlays on this suite.

Cost. "Single GPU in a few hours" (note I). On this cluster: 0.099 seconds of GPU work per update, 10 epochs on PushT about 4 to 6 GPU-hours with the faster loader and about 20 with the unchanged one; an evaluation planned at under half a GPU-hour (note handoff). TwoRoom has 0.23 times and Cube and Reacher 0.51 times the frames of PushT (computed from the table, with 3.9M for PushT). A full plan takes under one second (read).

Release. LeWorldModel: MIT; checkpoints for all four tasks on Hugging Face; baseline checkpoints (PLDM, DINO-WM with and without proprioception, goal-conditioned policies) on Google Drive (note I). stable-worldmodel: MIT; the README names the PushT dataset `galilai-group/lewm-pusht` (43 GB as HDF5) and no other dataset by name (read). CF-JEPA says it used "the datasets released with LeWM" for all four tasks (read).

What it would show. Claim 1 with overlays. Claim 2: the LeWorldModel authors write that on TwoRoom "the low diversity and low intrinsic dimensionality of this dataset make it difficult for the encoder to match the isotropic Gaussian prior enforced by SIGReg in a high-dimensional latent space", and that performance drops when the embedding dimension falls below about 184 (read); a size series on TwoRoom and PushT tests the claim where the baseline's own authors locate a weakness. Claim 3: clean frames are the little-noise regime, overlays the heavy-noise regime, PushT has a continuous true state; Reacher's arm "is thin and takes up little of the screen" (CF-JEPA, read), a mild small-object case. Claim 4: see the bottom line, item 5.

### 1.2 PLDM's suite (two rooms and mazes)

What. PLDM is an end-to-end JEPA world model with a variance and covariance regulariser; it is tested on 23 navigation datasets that vary data quality, amount and coverage, and on held-out maze layouts (note A). Numbers: Two-Rooms 98.0 with the full loss, 13.4 without the variance term (note A). Kind: offline, reward-free, planning. Frame-specific noise: none natively; overlays possible as in 1.1. Cost: not on the repository page (read). Release: MIT; datasets are described in readmes under `pldm_envs/`; no checkpoints named on the page (read). Shows: little beyond TwoRoom in 1.1, which is PLDM's task with PLDM's number already in the table. Navigation only. Not recommended as a separate suite; PLDM stays as a baseline row.

### 1.3 DINO-WM's tasks (PointMaze, Wall, Reach, PushT, rope, granular)

What. DINO-WM trains a predictor on frozen DINOv2 patch features and plans to a goal image. PointMaze: a ball with inertia in a maze, 2,000 random trajectories of 100 steps. Wall: two rooms and a door, 1,920 trajectories of 50 steps. Reach: the DeepMind Control arm, 3,000 trajectories of 100 steps. PushT: 18,500 trajectories. Rope and granular: a simulated arm moves a rope or about a hundred particles, simulated with Nvidia Flex, 1,000 trajectories of random actions each, scored by Chamfer distance (read).

Numbers (read, its Table 1; success for the first four, Chamfer distance for the last two, lower is better):

| Model | Maze / Wall / Reach / PushT | Rope / Granular |
|---|---|---|
| DINO-WM | 0.98 / 0.96 / 0.92 / 0.90 | 0.41 / 0.26 |
| DreamerV3, reward removed | 1.00 / 1.00 / 0.64 / 0.30 | 2.49 / 1.05 |
| IRIS | 0.74 / 0.04 / 0.18 / 0.32 | 1.11 / 0.37 |
| TD-MPC2, reward removed | 0.00 / 0.00 / 0.00 / 0.00 | 2.52 / 1.21 |

Kind: offline, reward-free, goal-image planning. Frame-specific noise: none; overlays possible. Cost: 100 epochs (read); training hardware not found; one CEM plan of 100 samples and 10 steps takes 53 seconds on an A6000, with 3.0 seconds per simulator step (read). Release: MIT, checkpoints for PointMaze, PushT, Wall, datasets also for rope and granular (note I). Shows: PushT and Reach are already in 1.1. PointMaze and Wall are solved by every working model (DreamerV3 reaches 1.00 without reward), so they are cheap sanity tasks with no room to show a gain. Rope and granular need a second simulator and only DINO-WM reports them. Drop rope and granular.

### 1.4 JEPA-WMs' tasks (PointMaze, Wall, PushT, Meta-World reaching, RoboCasa, DROID offline score)

What. Terver et al. sweep design choices for predictors on frozen encoders. Meta-World is a simulated arm suite; they use 12,600 episodes over 42 tasks and plan two reaching tasks. RoboCasa is a kitchen simulator; two tasks are planned zero-shot by the model trained on DROID. DROID is real robot data; the score is the error between planned and recorded actions on 16 lab videos (read, note A).

Numbers (read; percent, three seeds, 96 episodes per epoch averaged over the last 10 epochs):

| Model | Maze / Wall / PushT / MW reach / MW reach-wall | RoboCasa reach / place / DROID score |
|---|---|---|
| DINO-WM, reproduced | 81.6 / 64.1 / 66.0 / 44.8 / 35.1 | 19.1 / 21.7 / 39.4 |
| V-JEPA 2-AC, retrained | not run | 16.2 / 33.1 / 42.9 |
| JEPA-WMs best | 83.9 / 78.8 / 70.2 / 58.2 / 41.6 | 25.4 / 30.7 / 48.2 |

Kind: offline, reward-free, goal-image planning. Frame-specific noise: none; overlays possible. Cost (read): 50 epochs; minutes per epoch 48 on PushT and 23 on Meta-World with 32 H100, 5 on Maze and 1 on Wall with 16 H100. That is about 1,280, 613, 67 and 13 H100 GPU-hours per run (computed, assuming all GPUs for the whole time). Release: CC BY-NC 4.0, checkpoints for every setting and reproduced DINO-WM baselines (note I). Shows: claim 4 for a frozen-encoder base (a stochastic head on frozen features, note handoff Section 5.8), on Wall, Maze or Meta-World reaching, not on PushT at this cost. The RoboCasa and DROID columns belong to the real-world track. The same task names carry lower numbers than in 1.3 because the evaluation setups are harder, so the two tables do not mix.

### 1.5 OGBench visual tasks beyond Cube

What. OGBench is a benchmark for offline goal-conditioned RL with locomotion, manipulation and drawing tasks; pixel versions use 64 x 64 x 3 images (read). Five evaluation goals per task (read, README). Reference methods: goal-conditioned behaviour cloning, GCIVL, GCIQL, QRL, CRL, HIQL; results over 4 seeds for pixel tasks (read). Kind: offline, goal-conditioned; a goal image can be rendered (read). Frame-specific noise: none; overlays possible. Cost: `visual-puzzle-4x6-play-v0` has 5M transitions (read); other sizes not on the page. Release: MIT (read). Shows: harder manipulation (two cubes, a scene with drawer and buttons) if the project wants a step up after Cube. Caution: with OGBench's own 64-pixel cube data upsampled to 224, plain LeWorldModel scored 4 of 50 and 0 of 50 on two cubes (read, small-object paper), so LeWorldModel's 74 on Cube depends on its own 224-pixel dataset. stable-worldmodel lists `OGBScene` (read). Optional fifth task.

### 1.6 SLIM, the small-object pushing benchmark (Strohm et al., 2610.03137)

What. A 2D pushing task with several small objects, four difficulty tiers, 10,000 episodes of 200 steps from a scripted policy, a scripted controller as ceiling; built "at PushT-level compute" on stable-worldmodel (read). Numbers: plain LeWorldModel succeeds on 3 of 1,200 trials while reaching 98 percent on PushT; with one inverse-dynamics loss 0.348 +/- 0.016 (read). Per predictor step 0.37 percent of the frame changes, against 0.64 on PushT (read). Kind: offline, reward-free, goal-image planning. Frame-specific noise: none; overlays possible. Release: no code or data link in the source (read). Shows: the small-object regime of claim 3 inside the plans' protocol, with a published collapse of the baseline. Usable only if the authors release it or the environment is rebuilt from the appendix constants.

### 1.7 DeepMind Control with natural video backgrounds

What. Control tasks from pixels (walker, cheetah and others) where the plain background is replaced by a video from the Kinetics dataset (read, TPC and Denoised MDPs, both following DBC). Who reports: DBC, CVRL, TPC, Dreamer variants, Denoised MDPs, RePo, InfoPower (note H, read). Example: CVRL 941.5 against Dreamer 206.6 on walker-walk (note H). TPC uses six tasks, 1M environment steps, 3 seeds (read). Kind: reward-driven online RL. Distraction: a video, predictable. TPC's authors say so: "natural videos are in fact a source of temporally-predictive nuisance information" (read). Does not test claim 1. Cost: about 7 hours per 1M-step DreamerV3 run on one RTX 3080 Ti (read, R2-Dreamer). Shows: the predictable contrast only.

### 1.8 The Distracting Control Suite

What. An extension of DeepMind Control with three distractions: background videos from DAVIS 2017, colour changes of all bodies, camera pose changes; each either static (changes only between episodes) or dynamic (read). Kind: reward-driven RL. Distraction: none is redrawn per frame. The source says the dynamic setting is one "where distractions change smoothly between frames"; colours follow x_n = x_{n-1} + N(0, 0.03 beta); the camera follows a random walk with bounded velocity; the video "plays forwards or backwards", so "the background motion is always smooth and without cuts" (read). Release: code in the google-research repository (read); licence not checked. Does not test claim 1.

### 1.9 DMControl-GB (the generalisation benchmark of SODA)

What. Agents train in a fixed DeepMind Control environment and are tested on random colours (`color_easy`, `color_hard`) and video backgrounds (`video_easy`, `video_hard`) (read). Kind: reward-driven RL, train clean and test shifted. Distraction: videos and colour changes; it measures transfer to unseen appearance, not what a representation trained under noise keeps. Does not test claim 1.

### 1.10 Denoised MDPs: DeepMind Control variants and RoboDesk with distractors

What. Four variants per control task: noiseless, video background, video background plus sensor noise, video background plus camera jittering. RoboDesk is a simulated desk with an arm, extended with a TV playing Kinetics videos, flickering lights, a jittering camera and a noisy button sensor, at 96 x 96 (read). Results from 5 runs (read). Kind: reward-driven RL. Distraction, as implemented (read): camera jittering is "a smooth random walk, implemented as, at each step, Gaussian-perturbing acceleration, decaying velocity, and adding a pulling force"; sensor noise perturbs one reward sensor by "intensity of a patch of the natural video background"; on RoboDesk the camera follows "a 3D smooth random walk", the button sensor "is also offset by a random walk", the lights get "random jittering and flickering" with no further detail. So the jitter and sensor noise are temporally correlated or tied to the video; only the light flicker might be per-frame, and that is not stated. Does not test claim 1 as it stands.

### 1.11 TPC's random-background experiment

What. TPC (temporal predictive coding, the published loss nearest to ours, note H) reports one experiment on DeepMind Control "where the background is randomly chosen for each time step" (read). Kind: reward-driven RL. Distraction: redrawn per frame. This is the one model-based RL result found that matches claim 1. Result as read: the TPC representation "is unable to reconstruct the background but can reconstruct the agent with high fidelity"; Dreamer's representation "can reconstruct most of the image but not the agent itself"; "of the three models, only TPC successfully performs" (read). Numbers are in a figure. Which tasks, which image pool and how many seeds are not in the text read. No benchmark release was found for this setting. Shows: a published precedent to cite for claim 1 and for the reconstruction side of claim 3. Rebuilding it needs a reward-driven pipeline.

### 1.12 The 2026 robustness variants of the four-task suite

- CF-JEPA (2610.00727): N coloured rectangles at the image border, 49 pixels deep, each moving "along the image edge with a constant random velocity in the range [3, 18] pixels/step"; models are trained with the distractors (read). Success with N = 2, LeWorldModel / Sensorimotor World Model / CF-JEPA: Reacher 0.07 / 0.10 / 0.48, PushT 0.01 / 0.86 / 0.87, Cube 0.42 / 0.84 / 0.85, TwoRoom 0.33 / 0.98 / 0.95 (read). Predictable distraction. No code link in the source (read).
- ConfigWM (2610.27914): up to eight copies of the target object, recoloured, replaying trajectories tracked from other rollouts, on TwoRoom, PushT and Cube; baselines LeWorldModel, Sub-JEPA and others (read). Predictable distraction. Project page only (read).
- Flow-JEPA (2608.29029): a Gaussian pixel-noise patch in the background, centre "fixed within each rollout", magnitude s = 100, radius 35 (10 on PushT), described as out-of-distribution, so at test time only (read). LeWorldModel falls from 87 / 86 / 96 / 74 to 76 / 74 / 58 / 58 (TwoRoom / Reacher / PushT / Cube); Flow-JEPA holds 96 / 90 / 90 / 66 (read). Whether the noise values are redrawn in every frame is not stated in the text read. Code link in the source (read).
- ShiftWM-Bench (2612.01237): hidden changes of dynamics during an episode (friction, delay, actuator scale), not visual noise (read). Not relevant to claim 1; it shows the suite is the community's default.

What they show for us (my reading). Reviewers now expect a distractor result on this suite, and the baseline's published collapse (PushT 0.01 with two moving rectangles) is a strong reference row. But the moving rectangles and replayed objects are predictable, so the theory says our objective keeps them, and a goal image carries its own rectangles. The honest design is to run one of these beside the redrawn overlay and report both.

### 1.13 Offline datasets with exogenous information (ACRO, V-D4RL distractors)

What. ACRO releases offline pixel datasets on DeepMind Control tasks with added distraction, in three grades: a fixed background image; an image in a corner or on the side that "changes per episode", or one fixed video; a background image or video that changes per episode, or a grid of nine agents of which one is controlled (read). Kind: offline with reward; representation pretraining then offline RL (TD3 + BC), 10 seeds (read). Distraction: per episode or video, by design. The paper says "Exogenous noise which lacks temporal correlation (time-independent noise) is relatively easy to filter out in the representation" and focuses on the correlated kind (read). Release: a Google Drive folder (read); licence not checked. Does not test claim 1. Its vocabulary is useful: the exogenous-noise literature calls our frame-specific noise "time-independent exogenous noise", and treats it as the easy case.

### 1.14 "Noisy TV" tests

- Episodic Curiosity (Savinov et al., 1810.02274), DMLab navigation with a TV in the agent's view: "Noise: at every step a different noise pattern is shown on the TV screen, independently from agent's actions. The noise is sampled uniformly from [0, 255] independently for each pixel" (read). Redrawn per frame. Reward-driven exploration, 20M steps (read); too costly and off-protocol.
- ICM (Pathak et al., 1705.05363), VizDoom: "replacing 40% of the visual observation of the agent by white noise", "a fixed region of white noise" (read). The region is fixed; that the noise is redrawn per frame is implied, not stated. Reward-driven exploration.
- VJEPA (2601.14354): a linear toy with a distractor that is an AR(0.9) process, so partly predictable (note H).
- "Is the reconstruction loss culprit? An attempt to outperform JEPA" (Potapov et al., 2603.14131): a "TV-series" linear system with one noise parameter; JEPA looks more robust at first, and a gated predictive autoencoder matches or beats it (read, abstract). Whether its noise is redrawn per step is not on the abstract page.

These are toy or exploration settings. They are precedents to cite, not benchmarks to run.

### 1.15 The moving-dot test of Sobal et al. 2022 (2211.10831)

What. One dot moves on a square for 17 steps; the background carries uniform noise or a CIFAR-10 image at brightness alpha; the noise is either redrawn at each step or fixed within a sequence; 1M sequences for training; a linear probe for the dot's position; JEPA with VICReg or SimCLR, reconstruction, inverse dynamics; 3 seeds (read). Kind: offline, no reward, probe only. Result (read): "All methods work well when the noise is changing every frame"; JEPA methods "fail in the presence of fixed noise"; "Reconstruction performs well in all settings with alpha <= 1.5"; JEPA methods "do not require hyperparameter tuning to adapt to higher levels of changing noise, while reconstruction performs much worse with untuned hyperparameters". Release: code link in the source (read); licence not checked. What it shows for us: it is the JEPA community's own published version of the distinction the theory draws (changing noise excluded, persistent noise kept), from the group behind PLDM and LeWorldModel. Two cautions for the plan: reconstruction did not fail under changing noise at moderate brightness when tuned, which bears on the reconstruction side of claim 3; and it is a probe on a toy, with no planning. Its two noise types are the model for the control proposed in the bottom line, item 3. The project's synthetic worlds already cover the toy level (note handoff).

### 1.16 LIBERO-Plus

What. 10,030 perturbed versions of the LIBERO manipulation tasks in seven kinds; policies trained on plain LIBERO are tested without further training (note I, read). Numbers: see the table in note I (V-JEPA Policy 79.3 to 91.5, pi0.5 80.7 to 85.7, Cosmos Policy 82.2). Kind: policy learning from demonstrations. Which kinds are frame-specific noise: none clearly. "Sensor noise" is five image degradations at five severity levels: motion blur, Gaussian blur, zoom blur, fog, glass blur (read). The first four are fixed filters. Glass blur displaces pixels locally; whether the displacement is redrawn per frame is not stated. Layout, camera, robot start, language, light and background are set per episode (read). Frame-specific noise can be added as an overlay on camera images in the loader and at evaluation. Cost: one Cosmos Policy fine-tune is 3,072 H100 GPU-hours; V-JEPA Policy trains 21,360 steps on frozen features (note I). Shows: nothing for claim 1 as released; it is the real-world track's test (note handoff Section 5.8).

### 1.17 RoboCasa, CALVIN, Meta-World with visual perturbations

RoboCasa and RoboCasa365 (kitchen manipulation, policies from demonstrations, a 23-entry leaderboard with no JEPA planner; notes I and J) and CALVIN (language-conditioned chains, ABC to D split; note J, memory there) have no frame-specific noise natively as far as the notes say; nothing new was read on them in this session. Meta-World with distractions: a "Distracting MetaWorld" variant overlays moving DAVIS video backgrounds (snippet), again a video. A robustness study of frozen video encoders on Meta-World uses corruption and occlusion axes (note A, abstract only). All need a policy head or a large base model. Not for method development.

### 1.18 Standard model-based RL suites (reconstruction as the reference)

What. DeepMind Control from pixels (20 tasks, 1M steps), Meta-World MT1 (50 arm tasks trained one by one), Atari 100k (26 games, 400K frames), Crafter (a 2D survival game). DreamerV3, the reconstruction-based reference, reports all of them (memory; the R2-Dreamer repository lists run settings for each, read).

R2-Dreamer (ICLR 2026, 2603.18202) is the most useful entry point (read): a PyTorch reproduction of DreamerV3 with switchable representation losses in one codebase (`dreamer` with decoder, `infonce`, `dreamerpro`, and its own decoder-free loss), plus DMC-Subtle, five control tasks whose task-relevant object is shrunk (ball and string to 1/12, pole width to 1/20, reacher target to 1/3). It reports "substantially outperforms leading decoder-based and DA-reliant agents" on DMC-Subtle and parity with DreamerV3 elsewhere; numbers are in figures. Protocol: 5 seeds, 10 evaluation episodes per seed. Wall-clock for 1M steps of walker-walk on one RTX 3080 Ti: 4.4 hours for R2-Dreamer, 7.0 for its Dreamer reproduction, 10.4 for DreamerPro, 6.6 for the official DreamerV3 (read). So DMC-Subtle with 5 seeds is about 175 GPU-hours per method and all 20 tasks about 700, on that card (computed). Licence MIT; no checkpoints on the page (read).

Other 2026 decoder-free Dreamer variants: Dreamer-CDP matches Dreamer on Crafter; NE-Dreamer reports DeepMind Control and DMLab Rooms (snippet).

Kind: reward-driven online RL. Frame-specific noise: none natively; an observation wrapper can add the overlays, and TPC's random background (1.11) is the precedent. Shows: claim 4 for the generative variant (the decoder shown only the forecast, which is a one-line change to a Dreamer-style model, note handoff Section 5.8) against DreamerV3 in the same code; claim 3's small-object regime on DMC-Subtle, where the published account is that reconstruction wastes capacity on large irrelevant regions; and claim 3's noise regime with the overlay wrapper. Cost fits. The open point is that the plans use no reward; an actor trained in imagination and a reward head would be new parts.

### 1.19 Newer additions to stable-worldmodel

The platform paper (2605.21800, 20 May 2026) describes a data layer, tested baselines and planners, and environments "with controllable visual, geometric, and physical factors" for out-of-distribution tests (read, abstract). The README lists, beyond the four tasks: OGBench Scene, twelve DeepMind Control domains, classic control, four Fetch arm tasks, Craftax, and Atari; baselines DINO-WM, PLDM, LeWorldModel, goal-conditioned behaviour cloning, GCIVL, GCIQL (read). The factors of variation are per-environment appearance and physics parameters (PushT has 16); no noise, distractor or camera factor is named on the page (read). An earlier data point: DINO-WM on PushT falls from 94.0 to between 4.0 and 20.0 under such changes (note A). No leaderboard is described (read). Shows: the place where an overlay wrapper would be contributed so that others can run it.

## 2. Frame-specific noise in published benchmarks

Published experiments in which the distraction is redrawn independently in every frame, with the description as read:

| Source | Description as read | Setting |
|---|---|---|
| Sobal et al. 2022, 2211.10831 | "Temporally, the noise can be changing, i.e., each time step the background is resampled; or fixed, i.e., the background does not change with time, but still changes between sequences." Noise is uniform or "structured noise by overlaying CIFAR-10 images". | moving dot, offline, probe of position |
| TPC, 2106.07156 | "we conduct an experiment where the background is randomly chosen for each time step. In this setting, the only source of temporally-predictive information is the agent itself." | DeepMind Control, reward-driven |
| Episodic Curiosity, 1810.02274 | "at every step a different noise pattern is shown on the TV screen, independently from agent's actions. The noise is sampled uniformly from [0, 255] independently for each pixel." | DMLab exploration, reward-driven |
| ICM, 1705.05363 | "replacing 40% of the visual observation of the agent by white noise"; "a fixed region of white noise". Redrawing per frame is implied, not stated. | VizDoom exploration, reward-driven |
| Flow-JEPA, 2608.29029 | "We draw eps ~ N(0, s^2)" per pixel and channel, weighted by a Gaussian bump whose centre "remains fixed within each rollout". Redrawing per frame is not stated; applied at test time only. | the four-task suite, planning |

Published distraction that is not frame-specific, although often called noise:

| Source | What the distraction is, as read | Why it is predictable |
|---|---|---|
| DeepMind Control with natural video (DBC, TPC, CVRL, Denoised MDPs) | Kinetics video as background | a video |
| Distracting Control Suite | DAVIS video, colour random walk, camera random walk | "change smoothly between frames" |
| DMControl-GB | random colours, video backgrounds, at test only | video; per-frame status of colours not read |
| Denoised MDPs | video; camera "smooth random walk"; sensor offset by video patch intensity or "a random walk" | correlated in time |
| ACRO datasets | image or video changing "per episode"; fixed video; nine-agent grid | fixed within an episode, or a video |
| CF-JEPA | rectangles moving at "constant random velocity" | constant velocity |
| ConfigWM | recoloured objects replaying tracked trajectories | smooth object motion |
| LIBERO-Plus "sensor noise" | motion, Gaussian, zoom and glass blur, fog, at a fixed level | a fixed filter |
| AC-State robot | "TV, drinking birds, flashing lights" | videos and periodic motion |
| VJEPA "Noisy TV" toy | AR(0.9) process (note H) | autocorrelated |

Reading. For planning toward a goal image from offline data, no released benchmark with frame-specific noise was found; the plans' overlays would be the first on the community's standard suite. The nearest precedents are a toy (Sobal et al.) and one reward-driven experiment without a release (TPC). Two published statements cut against presenting such noise as hard: ACRO calls time-independent noise "relatively easy to filter out", and Sobal et al. find a tuned reconstruction model copes with changing noise at moderate brightness.

## 3. Not verified

- LeWorldModel's per-task success numbers are in a figure. The values used are those two later papers say they took from it (87 / 86 / 96 / 74), plus its own seed table for PushT.
- DINO-WM on PushT appears as 74 (quoted by Flow-JEPA) and 92.0 (LeWorldModel's seed table). That these are without and with proprioception is my reading.
- PushT data size: 20,000 episodes of average 196 steps (LeWorldModel, Sensorimotor World Models) against 18,000 episodes and 2.3M frames (CF-JEPA). DINO-WM's own table says 18,500 trajectories.
- LeWorldModel replanning: the fetch extraction reports that its appendix executes the whole optimised sequence and its method section the first K actions; ShiftWM-Bench says 25 actions are executed before replanning. Not reconciled.
- Whether stable-worldmodel hosts the TwoRoom, Reacher and Cube datasets under names not shown on the README; whether its factors of variation include any per-frame noise. The names of the factors were not on the page.
- Flow-JEPA: whether the Gaussian patch is redrawn per frame and whether it is applied to the goal image. TPC: tasks, image pool, seeds and numbers of the random-background experiment. ICM: per-frame redrawing. Denoised MDPs: how the light flicker is drawn. LIBERO-Plus: whether glass blur is redrawn per frame. DMControl-GB: whether colours change within an episode.
- Code and licences not checked: TPC, Denoised MDPs, Distracting Control Suite, DMControl-GB, ACRO datasets, Sobal et al. 2022, Sensorimotor World Models, Flow-JEPA. No code link found in the sources of CF-JEPA, ShiftWM-Bench, SLIM (2610.03137); ConfigWM has a project page only. Whether the content-geometry model (Ren et al.) has released code was not checked in this session.
- R2-Dreamer's results are in figures; its DMC-Subtle advantage is quoted from the text. Its repository's per-benchmark configs were not opened. GPU-hours for DMC-Subtle and the 20 tasks are my arithmetic for an RTX 3080 Ti, not for H200.
- DreamerV3's own protocols and numbers on DeepMind Control, Atari 100k, Crafter and Meta-World are from memory.
- JEPA-WMs GPU-hours are computed from minutes per epoch, epochs and GPU count. DINO-WM's training hardware and time were not found. PLDM's cost and checkpoints are not on its repository page.
- OGBench: sizes and names of the visual cube and scene datasets, episodes per goal. The README extraction did not show them.
- The costs on this cluster in 1.1 are the handoff's planning figures, not measurements made here.
- Abstract or snippet only: 2603.14131 ("TV-series" testbed), the stable-worldmodel platform paper 2605.21800, Dreamer-CDP, NE-Dreamer, "Distracting MetaWorld", LeWorldModel's NeurIPS 2026 listing.
- RoboCasa, CALVIN and Meta-World perturbation benchmarks: nothing was read in this session; the entry rests on the earlier notes and one snippet.
- The 21 sources were searched by keyword and read around the hits. A statement that something is "not stated" means it was not found that way.
- Four searches were run for per-frame distraction and for 2026 benchmarks. A benchmark with frame-specific noise could exist in a paper they did not return.
