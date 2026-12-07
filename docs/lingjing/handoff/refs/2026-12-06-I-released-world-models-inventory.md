Date 2026-12-06. Produced by a background agent. Every page was read through a fetch tool that returns an extraction of the page, not the raw page, so "read" below means "reported by that extraction from the named page". Read as a whole page (READMEs, model cards, leaderboards): GitHub facebookresearch/vjepa2, facebookresearch/robo_jepa, facebookresearch/jepa-wms, galilai-group/stable-worldmodel, lucas-maes/le-wm, gaoyuezhou/dino_wm, danijar/dreamerv3, nicklashansen/tdmpc2, nvidia-cosmos/cosmos-predict2.5, NVIDIA/Cosmos, roboterax/video-prediction-policy, ShuangLI59/unified_video_action, WEIRDLabUW/unified-world-model, AgibotTech/Genie-Envisioner, dreamzero0/dreamzero, Robert-gyj/Ctrl-World, bytedance/IRASim, bytedance/GR-1, thu-ml/Motus, alibaba-damo-academy/WorldVLA (now RynnVLA-002), OpenRobotLab/Seer, Robbyant/lingbot-va, LatentActionPretraining/LAPA, OpenDriveLab/UniVLA, Physical-Intelligence/openpi, moojink/openvla-oft, NVIDIA/Isaac-GR00T, sylvestf/LIBERO-plus, breez3young/VJEPA-Policy, the robocasa README, robocasa.ai/leaderboard.html, mimic-video.github.io, Hugging Face nvidia/Cosmos-Policy-LIBERO-Predict2-2B and lerobot/smolvla_base. Read in part (arXiv HTML, first 100,000 characters): 2609.37250v2 (V-JEPA Policy), 2603.22078v2 (WAM versus VLA robustness study), 2602.15922 (DreamZero), 2601.16163 (Cosmos Policy), 2504.02792 (UWM); 2412.14803 (VPP) with no truncation notice. Abstract page only: 2610.10515 (RoboJEPA), 2608.09381 (JEPA-WAM), 2602.10098 (VLA-JEPA), 2508.05635 (Genie Envisioner). Not opened (search snippets only): the official RoboArena leaderboard (two fetches failed), the aiwiki RoboArena page, 1X World Model pages, villa-X, DINO-world, the RoboCasa365 paper 2603.04356, Fast-WAM 2603.16666, Light-WAM 2606.08242, World Pilot, the NVIDIA "world action model" glossary, the mimic-video paper 2512.15692, and the papers of GR-2, Moto, AdaWorld, SmolVLA, pi0.5.

# I. Inventory of released world models for robot manipulation: latent (JEPA) family and video-generation family

Purpose: facts on release status, scale, cost and benchmark results, to judge which released models a university lab with 50 to 80 modern GPUs can run under one protocol. The two earlier project notes (2026-12-03-A and 2026-12-05-G in this folder) were read first and are not repeated; facts carried from them are marked.

## How to read the marks

- (read): reported by the fetch tool from the page named in the entry.
- (computed): my arithmetic from read numbers; the inputs are given.
- (from memory): not seen in this session. Treat as a lead.
- (snippet): from a search-result summary; the page itself was not opened. Weaker than read.
- (note A), (note G): carried from the two earlier project notes, which marked how they read it.
- "not on page" or "not found": looked for and not seen. This does not prove absence.

GPU-hours are always "number of GPUs times wall-clock hours" of the GPU type named.

## Bottom line

1. The latent family now has one released size series built for our purpose: RoboJEPA, eight predictor sizes from 22M to 8B parameters with intermediate checkpoints, on a frozen V-JEPA 2.1 encoder (read). Its licence is non-commercial (CC BY-NC-SA 4.0), which is fine for a paper.
2. The first-party JEPA world models (V-JEPA 2-AC, RoboJEPA, JEPA-WMs, DINO-WM, LeWM) are used by planning toward a goal image and report no LIBERO, CALVIN or SIMPLER number. The video family is used as a fine-tuned policy and reports exactly those. The two families meet only through third-party JEPA policies (V-JEPA Policy, VLA-JEPA, JEPA-WAM) on LIBERO and LIBERO-Plus, and through DROID as shared robot data.
3. A direct precedent exists: "Do World Action Models Generalize Better than VLAs? A Robustness Study" (Huawei, arXiv 2603.22078) runs released video world-action models and vision-language-action policies on LIBERO-Plus and RoboTwin 2.0-Plus, with a latency table (read). It contains no planning-style JEPA world model; its one JEPA entry is VLA-JEPA, classed as a hybrid.
4. Cost anchors that were read: Cosmos Policy LIBERO fine-tune, 64 H100 for 48 hours; VPP video stage, 8 A100 for 2 to 3 days; UWM pretraining, 4 A100 for 24 hours; UniVLA pretraining, 960 A100 GPU-hours; LAPA latent pretraining, 8 H100 for 34 hours.

---

## 1. JEPA / latent family

### 1.1 V-JEPA 2 and V-JEPA 2-AC (arXiv 2506.09985)

1. Release. Repo facebookresearch/vjepa2, MIT with some files Apache-2.0 (read). Encoders: ViT-L/16 300M, ViT-H/16 600M, ViT-g/16 1B at resolution 256, and ViT-g/16 1B at 384 (read). V-JEPA 2-AC: one checkpoint on the ViT-g encoder (read); predictor about 300M parameters, 24 layers (note G). No size series for the action-conditioned predictor.
2. Data and actions. Encoder: over 1 million hours of web video (note A), 22M videos (note G), no actions. Predictor: under 62 hours of DROID, one camera view, actions are inputs to the predictor, no reward or task labels (note A, note G).
3. Stages. Web-scale encoder pretraining; robot stage is the predictor on the frozen encoder, 94,500 iterations at batch 256 (computed from 4,500 + 85,500 + 4,500 in note G); no policy stage.
4. Compute. GPU count and hours of the robot stage: not on the README (read) and not in the notes. Inference: 16 seconds per action with cross-entropy-method planning, 800 samples per refinement step (note A). The encoder alone is a one-pass feature extractor.
5. Benchmarks. Real Franka, zero-shot, percent success for reach / grasp cup / grasp box / pick-and-place cup / pick-and-place box: V-JEPA 2-AC 100 / 60 / 20 / 80 / 50; Octo 100 / 10 / 0 / 10 / 10; Cosmos 80 / 0 / 20 / 0 / 0 (read on the README). 10 trials per task (note G). No LIBERO, CALVIN, SIMPLER, Meta-World (not found). As a frozen encoder inside a third-party policy (V-JEPA Policy's encoder table): V-JEPA 2 ViT-L 96.90 on LIBERO and 74.15 on LIBERO-Plus; the giant model 97.85 and 76.08 (read in 2609.37250v2).
6. Control. Planning by search toward one goal image (cross-entropy method).

### 1.2 V-JEPA 2.1 (arXiv 2603.14482)

1. Release. Same repo. ViT-B/16 80M, ViT-L/16 300M, ViT-g/16 1B, ViT-G/16 2B, all at 384 (read). The smaller models are distilled from the 2B model, not trained separately (note G), so this is a size series of students, not of independent trainings.
2. Data and actions. Image pool grown from 1M to 142M images plus video; no actions (note G).
3. Stages. Encoder only. No action-conditioned predictor of its own on the README (read). It is the frozen encoder under RoboJEPA and V-JEPA Policy.
4. Compute. 135,000 iterations plus a 12,000-iteration cooldown (note G); hardware not found.
5. Benchmarks as a frozen encoder in V-JEPA Policy: ViT-L 97.25 LIBERO, 79.25 LIBERO-Plus; ViT-G 97.70 and 78.37 (read).
6. Control. None by itself.

### 1.3 RoboJEPA (arXiv 2610.10515, Meta FAIR, 7 October 2026)

1. Release. Repo facebookresearch/robo_jepa exists, 104 stars, CC BY-NC-SA 4.0 (read). Predictor checkpoints at 22M, 50M, 100M, 300M, 1B, 2B, 4B, 8B, each with intermediate training-step checkpoints, plus an 8B DROID 720p three-view fine-tune (read). Table sizes 0.02B, 0.05B, 0.1B, 0.3B, 1.0B, 2.4B, 4.4B, 8.4B (note G). Encoder: frozen V-JEPA 2.1 ViT-G at 384, 1664-dimensional features (read). Training code and robot deployment code are released; converters for DROID and AgiBot World Alpha and Beta are there, others "will follow" (read).
2. Data and actions. 23 public manipulation datasets, 12 robot platforms, 15,022 hours of video (note G). Actions are inputs to the predictor, with per-robot action and state layouts (read). No language.
3. Stages. Encoder pretraining is inherited; robot stage is the predictor (flat learning rate, then cooldowns branched from checkpoints; note G); no policy stage.
4. Compute. Reported in floating-point operations only: 2e19 to 9.5e22 across the series (note A, note G); the README gives operations per iteration and the formula C = pre x 1000 x k + cool x 5000 (read). GPU type, count and hours: not on page. My conversion, under an assumed effective throughput of 3e14 operations per second per GPU (the assumption is from memory, not a page figure): 1e20 is about 93 GPU-hours, 1e21 about 930, 1e22 about 9,300, and 9.5e22 about 88,000 GPU-hours (computed). Time per planned action: not on page.
5. Benchmarks. RoboCasa planning tasks Reach, ObjectReach, ObstacleReach, ObjectPush in held-out kitchens, and a DROID held-out rollout error (read); no numeric results on the README (read). Abilities appear at compute thresholds: reaching near 1e20, obstacle avoidance near 1e21, pushing near 1e22 (note A). Real robot: the 8B model grasps at 67 percent against 22 for a vision-language-action policy with text goals, 30 episodes per task (note A, note G). No LIBERO, CALVIN, SIMPLER, Meta-World.
6. Control. Cross-entropy-method planning in latent space toward one goal image, zero-shot (read).

### 1.4 JEPA-WMs (Terver et al., arXiv 2512.24497)

1. Release. Repo facebookresearch/jepa-wms, CC BY-NC 4.0 (read). Checkpoints: DROID and RoboCasa (DINOv3 ViT-L/16, 256, predictor depth 12); Meta-World, PushT, PointMaze, Wall (DINOv2 ViT-S/14, 224, depth 6). Reproduced DINO-WM baselines for all five settings, and a "V-JEPA-2-AC(fixed)" baseline for DROID and RoboCasa (read). Parameter counts not on page.
2. Data and actions. Predictor trained on offline trajectories of each environment; for Meta-World 12,600 episodes over 42 tasks; DROID for the real-data model (note G). Actions are predictor inputs.
3. Stages. Frozen image or video encoder; predictor training per environment; no policy stage.
4. Compute. Not on page. DROID models train 315 epochs of 300 iterations (note G).
5. Benchmarks. Goal-image planning success on PointMaze, Wall, PushT, two Meta-World reaching tasks; an offline action score on DROID; two RoboCasa tasks zero-shot from the DROID model (note A). 96 episodes per epoch, 3 seeds for final models (note G). No numbers on the README (read).
6. Control. Planning by search; sampling planners with L2 cost won (note A).

### 1.5 DINO-WM (arXiv 2411.04983)

1. Release. Repo gaoyuezhou/dino_wm, MIT, 639 stars (read). Checkpoints for PointMaze, PushT, Wall on OSF; datasets also for deformable tasks (rope, granular) (read). One model size.
2. to 6. Frozen DINOv2 patch features, predictor with action inputs, cross-entropy-method planning to a goal image (read: planner=cem). PushT 0.90 success (note A). No manipulation benchmark from the list. Compute not on page.

### 1.6 LeWorldModel (LeWM, arXiv 2603.19312) and stable-worldmodel (arXiv 2602.08968)

1. Release. Repo lucas-maes/le-wm, MIT; about 15M parameters; checkpoints for PushT, Cube, TwoRooms, Reacher on Hugging Face (quentinll); baseline checkpoints (PLDM, LeJEPA, IVL, IQL, GCBC, DINO-WM, DINO-WM without proprioception) on Google Drive (read). stable-worldmodel: MIT; implements DINO-WM, PLDM, LeWM, goal-conditioned behaviour cloning and two offline reinforcement-learning baselines; planners CEM, iCEM, MPPI, gradient, and others; over 30 environment ids including OGBench Cube and Scene, DeepMind Control, PushT, TwoRoom, Fetch (read). No LIBERO, Meta-World or RoboCasa in the listed environments (read).
2. Data and actions. Trained end to end from pixels on each task's offline data; actions are predictor inputs (note A).
3. Stages. One stage, no web-scale pretraining.
4. Compute. "Single GPU in a few hours"; plans "up to 48x faster than foundation-model-based world models" (read, abstract quoted on the README).
5. Benchmarks. PushT 96 percent (note A). Toy and small 3D tasks only.
6. Control. Planning by search.

### 1.7 DINO-world (arXiv 2507.19468)

Release: no repository, weights or release notice found by one search (snippet); the earlier memory note says the same for LeVJEPA. Pretrained on about 60M web videos on frozen DINOv2, then fine-tuned with action blocks for 25 epochs per environment; planning on PushT, Wall, PointMaze (note G, snippet). Not usable "as released".

### 1.8 Policies built on JEPA latents (third-party; the latent family's entries on LIBERO)

**V-JEPA Policy** (arXiv 2609.37250, 29 September 2026, v2 10 October 2026).
1. Release. Code at github.com/breez3young/VJEPA-Policy, MIT; checkpoints (LIBERO, RoboCasa-GR1, DROID-pretrained predictor) are announced as planned, with no download links yet (read).
2. Data and actions. Frozen V-JEPA 2.1 encoder; a language-conditioned future-latent predictor and a flow-matching action head, 0.9B parameters total, 0.6B trainable (read). Optional predictor pretraining on DROID video and instruction pairs at 5 Hz from two cameras, without action labels (read). Actions are outputs.
3. Stages. Inherited encoder; optional action-free DROID predictor stage (100,000 updates, global batch 192, eight GPUs, type not found); one downstream stage per benchmark (LIBERO 21,360 steps at batch 128; RoboCasa-GR1 50,000 steps at batch 256) (read).
4. Compute. GPU type and hours not found. Inference 178 ms mean on one RTX 4090, 4.66 GiB peak memory, 10 Euler steps; in the same table pi0.5 159 ms, FastWAM 203 ms (read). No video generation at test time.
5. Benchmarks (read). LIBERO Spatial / Object / Goal / Long / average: from scratch 97.2 / 98.0 / 97.0 / 96.8 / 97.3; with the pretrained predictor 98.0 / 99.2 / 98.8 / 98.8 / 98.7. LIBERO-Plus total, trained on LIBERO only: 79.3 and 91.5. RoboCasa-GR1 tabletop: 50.92 and 55.58 (GR00T N1.6 47.60, pi0.5 37.00, ABot-M0 58.30). Real robot: Table Cleanup 55 to 75 percent, Saucer Racking 35 to 85 percent with the pretrained predictor.
6. Control. Policy head trained jointly with the predictor on frozen encoder features.

**VLA-JEPA** (arXiv 2602.10098). A JEPA-style latent prediction objective added to a vision-language-action model (Qwen3-VL-2B backbone per 2603.22078, read); two stages, JEPA pretraining then action-head fine-tuning (read, abstract). A public checkpoint was used by the robustness study (read) and a LeRobot port exists (snippet). LIBERO 96.2 / 99.6 / 97.2 / 95.8 / 97.2 as quoted in the V-JEPA Policy table (read). LIBERO-Plus 77.9 in 2603.22078 and 79.5 in the V-JEPA Policy table (both read; they disagree).

**JEPA-WAM** (arXiv 2608.09381, 10 August 2026). Latent world-action model in a pretrained V-JEPA space with a shared predictor for future latents and actions; LIBERO-Plus 79.2, and 86.3 when applied to a pretrained pi0.5 (read, abstract). No code or weight link on the abstract page, only a project page (read). The V-JEPA Policy table quotes it at 96.7 on LIBERO and 77.9 on LIBERO-Plus (read).

**Not found:** "La-JEPA" and "LeWAM" returned nothing in one search. **LeVJEPA** (arXiv 2612.06223) is an encoder without an action predictor; it reports LIBERO with a policy on the frozen encoder (note G).

### 1.9 Established reinforcement-learning world models

**DreamerV3.** Repo danijar/dreamerv3, MIT; no pretrained checkpoints mentioned; size presets exist (only size50m is named on the README) (read). Six sizes from 12M to 400M parameters in the paper (note G). Trained online with reward; reconstruction-based latent model; control by an actor trained in imagination (from memory).

**TD-MPC2.** Repo nicklashansen/tdmpc2, MIT; over 300 checkpoints; multitask checkpoints at 1M, 5M, 19M, 48M, 317M parameters for the 30-task and 80-task sets; the two datasets released; Meta-World is one of the domains (read). 545M and 345M transitions (note G). Cost 3.7 to 33 GPU-days from smallest to largest (note G). Inference of the 317M model needs about 8 GB of GPU memory, training it at least 24 GB (read). Needs reward; control by planning (MPPI) with a learned value (from memory). This is the only older model with a released size series and Meta-World coverage.

---

## 2. Video-generation family

### 2.1 NVIDIA Cosmos-Predict2 / 2.5 and Cosmos 3

1. Release. cosmos-predict2.5: code Apache 2, models under the NVIDIA Open Model License (read). Checkpoints: 2B (pretrained, post-trained, distilled) and 14B (pretrained, post-trained); robot variants at 2B: "action-cond" (action input), "multiview-agibot" (three cameras), and "policy" ("post-trained on Libero and RoboCasa") (read). The repo is in limited maintenance since Cosmos 3 (read). Cosmos 3 (repo NVIDIA/Cosmos, released May 2026, licence OpenMDW-1.1): Super 64B, Nano 16B, Edge 4B; a "Generator" tower that outputs vision, audio and action; post-trained examples include Policy-DROID for Nano and for Edge (read).
2. Data and actions. Pretraining hours not on either README (read). The first Cosmos was pretrained on 20 million hours of video (note A). Robot data of the action-conditioned 2B variant: not on page (Bridge, from memory).
3. Stages. Web-scale video pretraining; robot post-training with actions as inputs (world model) or outputs (policy).
4. Compute. Post-training compute not on page. Cosmos 3 hardware: Super on H200, B200, GB200; Nano on RTX Pro 6000, H100, B200; Edge on Jetson AGX Orin, Thor, RTX Pro 6000 (read).
5. Benchmarks. None on either README (read). As a planner in the V-JEPA 2 lab test Cosmos took 4 minutes per action (note A).
6. Control. See Cosmos Policy; Cosmos 3 ships DROID policies directly.

### 2.2 Cosmos Policy (arXiv 2601.16163, January 2026; ICLR 2026 poster per search listing)

1. Release. Checkpoints on Hugging Face: LIBERO, RoboCasa, ALOHA policy, ALOHA planning model; all 2B, from Cosmos-Predict2-2B-Video2World; licence NVIDIA One-Way Noncommercial (read). Code and training data are stated as released on the project page (snippet).
2. Data and actions. One post-training stage on benchmark demonstrations; the model outputs actions, future states and values jointly; no architecture change (read, snippet).
3. Stages. Web-scale video pretraining (inherited); no separate robot-domain stage; fine-tuning per benchmark.
4. Compute (read). LIBERO: 40K steps, 64 H100, global batch 1,920, 48 hours, so 3,072 H100 GPU-hours (computed). RoboCasa: 45K steps, 32 H100, 48 hours, 1,536 GPU-hours (computed). ALOHA: 50K steps, 8 H100, 48 hours, 384 GPU-hours (computed). Inference: 6.8 GB of GPU memory on LIBERO without planning; 5 denoising steps; with planning about 5 seconds per action chunk. Independent measurement: 390 ms per inference, 6.2 times pi0.5 (read in 2603.22078).
5. Benchmarks (read). LIBERO 98.1 / 100.0 / 98.2 / 97.6 / 98.5, trained on 50 demonstrations per task, 500 per suite. RoboCasa, 24 tasks, 50 human demonstrations per task, 50 trials per task, 3 seeds: 67.1 (baselines in its table with their demonstrations per task: Video Policy 66.0 with 300, FLARE 66.4 with 300, GR00T N1.5 64.1 with 300, pi0 62.5 with 300, UWM 60.8 with 1,000, UVA 50.0 with 50). LIBERO-Plus total 82.2 for the released checkpoint (read in 2603.22078). Without video pretraining: LIBERO 94.6. Planning adds about 12.5 points on two hard ALOHA tasks.
6. Control. Full fine-tuning into a policy; optional planning by best-of-N sampling scored by the predicted value of predicted future states.

### 2.3 Video Prediction Policy (VPP, arXiv 2412.14803)

1. Release. Repo roboterax/video-prediction-policy, MIT (read). Checkpoints: svd-robot (video model fine-tuned on Something-Something v2, Open X and their dexterous-hand data), svd-robot-calvin, dp-calvin (CALVIN policy). No Meta-World policy checkpoint on the page (read). Base: Stable Video Diffusion, 1.5B parameters (read).
2. Data and actions. Video stage: 193,690 human trajectories and 179,074 robot trajectories, plus CALVIN and Meta-World video; no action labels are mentioned for this stage (read). Actions are outputs of a separate policy.
3. Stages. Web-scale video model (inherited); robot-domain video fine-tuning without actions; diffusion policy on the video model's internal features.
4. Compute (read). Video stage 2 to 3 days on eight A100, so 384 to 576 A100 GPU-hours (computed). Policy stage 6 to 12 hours on four A100, 24 to 48 GPU-hours (computed). Inference: one forward pass of the video model as a feature extractor, no video generation, under 160 ms, control at 7 to 10 Hz on an RTX 4090.
5. Benchmarks (read). CALVIN ABC to D average length 4.33. Meta-World, 50 tasks, 50 demonstrations per task: 68.2 percent (GR-1 57.4, Susie 41.0, RT-1 34.6, Diffusion Policy 27.9). Real Franka 0.85 seen and 0.73 unseen; dexterous hand 0.75 seen. No LIBERO.
6. Control. Policy head on features of the fine-tuned video model.

### 2.4 GR-1 and GR-2

GR-1: repo bytedance/GR-1, Apache-2.0; CALVIN checkpoints only (ABC to D and ABCD to D); evaluation scripts; the video-pretrained checkpoint is not listed (read). CALVIN success 88.9 to 94.9 percent in the abstract (read). Meta-World 57.4 percent in VPP's table (read). Pretrained on Ego4D video without actions, then fine-tuned to output actions and a future frame (from memory). GR-2: no weights or code released (from memory; not checked this session).

### 2.5 Unified Video Action model (UVA)

Repo ShuangLI59/unified_video_action, MIT; checkpoints for PushT, PushT multitask, LIBERO-10, and a real multitask UMI model; initialised from a pretrained VAE and the MAR image generator, not from a video model (read). Compute: UMI training on 8 H100, about 2 days for the video stage and 2 more for the joint video and action stage, 768 H100 GPU-hours (read; total computed). LIBERO-Long 90.0 and RoboCasa 50.0 with 50 demonstrations, as quoted in the Cosmos Policy tables (read). Control: joint video and action model; actions can be decoded without generating video (from memory).

### 2.6 Unified World Models (UWM, arXiv 2504.02792)

Repo WEIRDLabUW/unified-world-model, no licence stated; checkpoints: LIBERO-90 pretrained, DROID pretrained, DROID cotrained with video (read). Diffusion transformer of depth 12 and width 768, frozen SDXL image VAE, ResNet-18 image encoder; parameter count not found (read). Data: 2,000 DROID trajectories with actions plus 2,000 more with actions removed (read). Compute: 100K steps, 24 hours on 4 A100, 96 GPU-hours (read; total computed); fine-tuning 10K to 50K steps. Benchmarks: pretrain on LIBERO-90, fine-tune on five LIBERO-10 tasks, 0.79 average (Diffusion Policy 0.71, GR1 0.58); real Franka tasks 0.60 to 0.86 (read); RoboCasa 60.8 with 1,000 demonstrations in the Cosmos Policy table (read). Control: one model used as policy, forward dynamics, inverse dynamics or video predictor by setting the two diffusion timesteps; 10 sampling steps, 10 Hz control (read).

### 2.7 Genie Envisioner (arXiv 2508.05635, AgiBot)

Repo AgibotTech/Genie-Envisioner; Apache 2.0 for the adapted model code, CC BY-NC-SA 4.0 for the rest (read). Released: GE-Base (slow and fast variants; VAE and tokenizer from LTX-Video 2B), GE-Act for CALVIN, GE-Sim built on Cosmos-Predict2-2B (read). Pretraining data: AgiBotWorld-Beta (read); 3,000 hours of one embodiment per the table in 2603.22078 (read). Compute not on page. Benchmarks: GE-Act LIBERO 94.4 and LIBERO-Plus 80.3, latency 300 ms, 4.8 times pi0.5 (read in 2603.22078). Note: the GE README lists only a CALVIN GE-Act checkpoint, while 2603.22078 says it used a released GE-Act checkpoint on LIBERO; not resolved. Control: flow-matching action decoder on the video model's latents.

### 2.8 Ctrl-World (arXiv 2510.10125) and IRASim: action-conditioned simulators, not policies

Ctrl-World: MIT; one checkpoint trained on DROID (about 95k trajectories, 564 scenes), built on Stable Video Diffusion; actions are inputs; training on eight A100 or H100 per node, one or two nodes, days not on page; about 10 seconds per interaction step on an A100, 5 on an H100 (read). Use: policy evaluation in the loop and synthetic data (read). IRASim: Apache-2.0; checkpoints for RT-1, Bridge and Language-Table (29 to 34 GB each); generates video of a given action trajectory; no compute or benchmark numbers on the page (read).

### 2.9 DreamZero (arXiv 2602.15922, NVIDIA GEAR, February 2026)

1. Release. Repo dreamzero0/dreamzero, Apache 2.0 (read). Checkpoints: DreamZero-DROID (14B, for inference) and DreamZero-AgiBot (about 45 GB, for fine-tuning to new robots); base Wan2.1-I2V-14B-480P; an optional Wan2.2-TI2V-5B backbone is described for lower memory (read). The AgiBot pretraining data is not released (read).
2. Data and actions. About 500 hours of AgiBot teleoperation (7.2K episodes, 22 environments); the DROID model uses DROID only, successful episodes, three cameras; video and action chunks are denoised jointly (read).
3. Stages. Web-scale video model (inherited); robot stage with actions as outputs together with video; optional short adaptation (55 trajectories, about 30 minutes, for a new robot).
4. Compute (read). Pretraining 100K steps at global batch 128; post-training 50K steps per task; GPU type and count not found. Inference: at least 2 GPUs; README gives about 0.6 seconds per inference on GB200 and about 3 seconds on H100; the paper gives about 150 ms per action chunk with the one-step "Flash" variant on 2 GB200 and about 7 Hz. Video is generated at test time.
5. Benchmarks (read). DROID Franka, unseen tasks: 49 percent task progress and 22.5 percent success, against GR00T N1.6 31 and 12.5, pi0.5 33 and 7.5. AgiBot seen tasks 62.2 percent task progress against 27.4 for the best pretrained vision-language-action baseline. RoboArena: the README says rank 1 on RoboArena and MolmoSpaces without scores; a third-party wiki dated 1 November 2026 agrees that DreamZero is first and pi05_droid second among policies with at least 100 comparisons (snippet). No LIBERO, RoboCasa, CALVIN, SIMPLER.
6. Control. The joint video and action model is the policy.

### 2.10 Wan-based world-action models: LingBot-VA and Motus

**LingBot-VA.** Repo Robbyant/lingbot-va, Apache 2.0; checkpoints: base, post-trained on RoboTwin, post-trained on LIBERO-Long (read). Wan2.2-5B base (read in 2603.22078); 16,000 hours of cross-embodiment pretraining per that paper's table (read). Video and action tokens interleaved in one autoregressive sequence (read). Post-training example uses 8 GPUs, hours not on page; inference 18 to 24 GB of GPU memory (read); 480 ms per inference in its real-world setting and 5,230 ms in its RoboTwin setting (read in 2603.22078). LIBERO 98.5 / 99.6 / 97.2 / 98.5 / 98.5; RoboTwin 2.0 92.9 easy and 91.6 hard (Motus 88.7 and 87.0; pi0.5 82.7 and 76.8) (read). RoboTwin 2.0-Plus total 74.2 (read in 2603.22078).

**Motus.** Repo thu-ml/Motus, Apache-2.0; three checkpoints: stage 1 video model on Wan2.2-5B, stage 2 latent-action pretrained, stage 3 RoboTwin 2.0 fine-tuned; no LIBERO checkpoint (read). About 8B parameters in total (Wan2.2-5B 5.00B, Qwen3-VL-2B 2.13B, action expert 642M, understanding expert 254M) (read). Latent actions from optical flow let it use video without action labels (read). Training needs more than 80 GB per GPU; inference 24 to 41 GB (read); 1,175 ms per inference, 18.6 times pi0.5 (read in 2603.22078). RoboTwin 2.0 87.02 percent; RoboTwin 2.0-Plus 71.5 (read).

Others named by sources and not opened: Fast-WAM (arXiv 2603.16666; video model as a one-pass encoder; LIBERO 97.6 and LIBERO-Plus 51.5 in the V-JEPA Policy table; no public checkpoints as of April 2026 per 2603.22078), GigaWorld-Policy (no public checkpoints then; a "GigaWorld-Policy 0.1" entry on the RoboCasa365 leaderboard is marked open source), Light-WAM (arXiv 2606.08242, 0.44B trainable, LIBERO 97.2; snippet), World Pilot (LIBERO-Plus 84.7; snippet), ImageWAM (LIBERO 98.4, LIBERO-Plus 83.1 in the V-JEPA Policy table).

### 2.11 WorldVLA / RynnVLA-002, Seer, mimic-video, 1X World Model

**WorldVLA, now RynnVLA-002** (Alibaba DAMO). Apache 2.0; built on Chameleon (a script name says 7B); one autoregressive model for images and actions; checkpoints for the four LIBERO suites as a policy at 256, and as a world model and an "action world model" at 512 (read). LIBERO with continuous actions 99.0 / 99.8 / 96.4 / 94.4, cited as 97.4 average (read). WorldVLA scores 25.0 on LIBERO-Plus (read on the LIBERO-Plus README). Compute not on page.

**Seer** (predictive inverse dynamics). Apache 2.0; checkpoints for CALVIN ABC to D (Seer and Seer-Large) and a DROID-pretrained model; CALVIN average length 3.98 and 4.30 (read). LIBERO checkpoints not on page.

**mimic-video** (arXiv 2512.15692). Code (github.com/mimic-video/mimic-video) and checkpoints (Hugging Face jonpai/mimic-video) are linked from the project page; Cosmos-Predict2 backbone fine-tuned on task video; a flow-matching action decoder works as an inverse dynamics model on partially denoised video latents; LIBERO 77 percent with one episode per task; SIMPLER and LIBERO full numbers not on the page (read). A search summary describes the backbone as frozen; the project page says fine-tuned (conflict noted).

**1X World Model.** Announced 12 January 2026; 14B video model plus inverse dynamics; about 900 hours of human egocentric video then 70 hours of robot data per a secondary report; no weights, code or licence found (snippet). Not usable.

---

## 3. The action-free route (latent actions learned from video)

**LAPA.** MIT for code and weights; released: the latent-action quantiser trained on Open X and LAPA-7B pretrained on Open X; no fine-tuned checkpoints (read). Pretraining uses no action labels; latent pretraining took 8 H100 for 34 hours, 272 GPU-hours (read; total computed); real-robot fine-tuning on 4 A100 (read). No benchmark numbers on the page.

**UniVLA** (OpenDriveLab). Apache-2.0; released: latent action models, univla-7b (Open X plus Ego4D), Bridge-only and human-only variants, fine-tuned checkpoints for LIBERO, CALVIN, R2R, SimplerEnv Bridge (read). Pretraining 32 A100 for 20,000 steps, about 960 A100 GPU-hours, about 30 hours wall-clock (read; hours computed); subsets about 200 GPU-hours (read). LIBERO 96.5 / 96.8 / 95.6 / 92.0 / 95.2; SimplerEnv WidowX 47.9 (read). LIBERO-Plus 43.9 on the benchmark README and 42.9 in 2603.22078 (both read).

**villa-X** (Microsoft, arXiv 2507.23682, ICLR 2026 poster). Code at github.com/microsoft/villa-x; evaluated on SIMPLER and LIBERO; whether checkpoints are downloadable was not confirmed (snippet). **Moto** and **AdaWorld**: not checked this session; both have public code (from memory).

**Action-free robot stages inside other entries:** V-JEPA Policy (DROID video without actions, LIBERO-Plus 79.3 to 91.5), VPP (video fine-tuning without actions), UWM (2,000 action-free DROID trajectories), Motus (optical-flow latent actions), DreamZero (video-only demonstrations from another robot or humans, 10 to 20 minutes, over 42 percent relative gain; snippet).

---

## 4. Action-only reference policies

**pi0 / pi0.5 (openpi).** Apache-2.0; base checkpoints pi0, pi0-FAST, pi0.5, pretrained on "10k+ hours of robot data"; fine-tuned: pi0.5-LIBERO, pi0.5-DROID, pi0-FAST-DROID, pi0-DROID, three ALOHA models; nothing newer than pi0.5 in the repo (read). Memory: inference over 8 GB, LoRA fine-tuning over 22.5 GB, full fine-tuning over 70 GB (read). LIBERO for pi0.5: 98.8 / 98.2 / 98.0 / 92.4 / 96.9, as quoted by Cosmos Policy and LingBot-VA (read). LIBERO-Plus: 85.7 in 2603.22078, 80.7 in the V-JEPA Policy table (both read). Latency 63 ms (read in 2603.22078). RoboCasa365 leaderboard 16.9 (read).

**OpenVLA-OFT.** MIT; 7B; LIBERO checkpoints; fine-tuning on 1 to 8 GPUs with 27 to 80 GB; inference about 16 GB (read). LIBERO 97.6 / 98.4 / 97.9 / 94.5 / 97.1 as quoted by others (read). LIBERO-Plus 69.6, and 79.6 after training on LIBERO-Plus data (read).

**GR00T N1.7** (latest on the Isaac-GR00T README; N1.5 and N1.6 are previous releases; no N2 listed). Code Apache 2.0, weights NVIDIA Open Model License; 3B base; fine-tuned checkpoints for LIBERO, DROID, SimplerEnv Bridge and Fractal; pretraining on about 20K hours of human egocentric video plus robot data; fine-tuning wants 40 GB or more; inference 16 GB or more, about 40 Hz with TensorRT on an RTX Pro 6000 (read). Benchmark numbers not on the README. Elsewhere: N1.6 at 47.6 on RoboCasa-GR1 (read in 2609.37250v2); N1.5 at 23.9 and N1.6 at 21.9 on the RoboCasa365 leaderboard (read). A vendor glossary says a "GR00T 2 model, based on DreamZero" is first on RoboArena (snippet; not verified).

**SmolVLA.** Apache-2.0; 0.5B parameters; no results or compute on the model card (read). About 87 to 88 percent LIBERO average in its paper (from memory).

---

## 5. Benchmarks and leaderboards that were read

**LIBERO.** Four suites of 10 tasks, 50 demonstrations per task (read on the Cosmos Policy card). Standard evaluation of 50 trials per task (from memory). Saturated: every strong entry sits between 96.7 and 98.7.

**LIBERO-Plus** (repo sylvestf/LIBERO-plus). 10,030 perturbed tasks, one trial each, seven perturbation kinds: camera, robot initial state, language, light, background, sensor noise, layout (read). Policies trained on plain LIBERO are tested without further training. Totals gathered from three sources (all read):

| Model | Family | LIBERO-Plus total | Source |
|---|---|---|---|
| V-JEPA Policy, action-free DROID predictor | latent policy | 91.5 | 2609.37250 |
| pi0.5 | action-only | 85.7 / 80.7 | 2603.22078 / 2609.37250 |
| ImageWAM | video | 83.1 | 2609.37250 |
| Cosmos Policy | video | 82.2 | 2603.22078 |
| GE-Act | video | 80.3 | 2603.22078 |
| V-JEPA Policy, from scratch | latent policy | 79.3 | 2609.37250 |
| VLA-JEPA | latent hybrid | 77.9 / 79.5 | 2603.22078 / 2609.37250 |
| JEPA-WAM | latent policy | 77.9 / 79.2 | 2609.37250 / own abstract |
| OpenVLA-OFT | action-only | 69.6 | benchmark README |
| pi0 | action-only | 53.6 (69.4 rerun) | README / 2603.22078 |
| Fast-WAM | video | 51.5 | 2609.37250 |
| UniVLA | latent actions | 43.9 / 42.9 | README / 2603.22078 |
| WorldVLA | video, autoregressive | 25.0 | benchmark README |

**Latency per inference on one unnamed device** (read in 2603.22078): pi0.5 63 ms; X-VLA 195; GE-Act 300; Cosmos Policy 390; LingBot-VA 480 (real-world setting) and 5,230 (RoboTwin setting); Motus 1,175.

**RoboCasa.** Older protocol: 24 tasks; Cosmos Policy used 50 human demonstrations per task (read). **RoboCasa365** (arXiv 2603.04356): 365 tasks, 2,500 kitchens, over 600 hours of human and over 1,600 hours of generated demonstrations (read on the README); MIT code, CC BY 4.0 data (read). Leaderboard protocol: 50 tasks in three splits (18 atomic seen, 16 composite seen, 16 composite unseen), training on the fixed "Human300" set (read). 23 entries (read); dates inferred from file names. Top open-source entries labelled world-action model: Motubrain 2.0 62.1, Innata-0-WAM (BAAI) 61.0, WorldDreamer v5 57.5, LoopWAM 48.5, PatchWAM 47.6, ABot-M0.5 40.3, GigaWorld-Policy 0.1 20.7. Closed: ProWAM (Meta) 48.1. Reference rows: GR00T N1.5 23.9, GR00T N1.6 21.9, pi0.5 16.9, pi0 14.8, Diffusion Policy 6.1. Rank 1 is an agent wrapper (HexaShell, 79.5). None of these new names was checked beyond the leaderboard, and none is a model on the candidate list. No JEPA planning model is on it.

**RoboArena.** Real DROID robots at several universities, pairwise blind comparisons; the paper had 7 policies and 612 comparisons (snippet). Official leaderboard not opened (404 and an empty page). A third-party wiki dated 1 November 2026 lists 24 policies with DreamZero first and pi05_droid second, and warns that scores move by hundreds of points between weekly fits (snippet).

**CALVIN** (ABC to D average length): VPP 4.33, Seer-Large 4.30, Seer 3.98 (read). **Meta-World:** VPP 68.2 percent on 50 tasks with 50 demonstrations each (read); JEPA-WMs plans on two reaching tasks (note A); TD-MPC2 includes it with reward (read). **SIMPLER:** UniVLA 47.9 on WidowX (read); GR00T N1.7, mimic-video, villa-X report it (read, snippet). **RoboTwin 2.0:** LingBot-VA 92.9 / 91.6, Motus 87.0 (read).

---

## 6. A direct precedent for the planned paper

"Do World Action Models Generalize Better than VLAs? A Robustness Study", Zhang et al., Huawei, arXiv 2603.22078, v2 of 1 April 2026 (read in part). It takes released checkpoints of three video world-action models (Cosmos Policy, GE-Act, LingBot-VA), two hybrids (Motus, VLA-JEPA) and many vision-language-action policies, and tests them on LIBERO-Plus and a perturbed RoboTwin 2.0. Conclusions: the video models are robust to noise, light and layout; camera and robot-initial-state shifts remain hard; pi0.5 is competitive through data diversity; the video models are at least 4.8 times slower per inference. It did not run DreamZero ("prohibitively expensive" to retrain, proprietary data), GigaWorld-Policy or Fast-WAM (no public checkpoints at the time). It has no planning-style latent world model (V-JEPA 2-AC, RoboJEPA, JEPA-WMs, DINO-WM, LeWM), no matched robot-domain data, no size axis, and no cost accounting. Earlier notes cover World-in-World, WorldArena and the others; they are not repeated.

---

## 7. Synthesis (my judgment unless a mark says otherwise)

### (a) Who is state of the art and representative, December 2026

**Latent / JEPA community.**
1. RoboJEPA. The newest first-party model from the group that defines the family, the largest (8B), the only one with a released size series (eight sizes with intermediate checkpoints), trained on 15,022 hours of public robot data. A comparison without it would look dated.
2. V-JEPA 2-AC, with the V-JEPA 2 and 2.1 encoders. The model every paper in both families cites as "the JEPA world model"; the released predictor is one size. JEPA-WMs is the companion that gives released checkpoints in simulation (RoboCasa, Meta-World) plus reproduced DINO-WM baselines.
3. For the policy use of JEPA latents: V-JEPA Policy (best LIBERO-Plus number found, 91.5, but checkpoints not yet released) and VLA-JEPA (public checkpoint, already on LIBERO-Plus in an independent study).
LeWM and DINO-WM are the expected small references on toy tasks; they have no manipulation benchmark from the list. TD-MPC2 (five sizes) and DreamerV3 are the expected reinforcement-learning references, but they need reward.

**Video-generation community.**
1. Cosmos Policy on Cosmos-Predict2-2B: top LIBERO (98.5), RoboCasa 67.1 with 50 demonstrations, released checkpoints, a main-conference paper, already independently re-evaluated. The Cosmos line also gives sizes (2B and 14B; Cosmos 3 at 4B, 16B, 64B with DROID policies).
2. DreamZero: reported first on RoboArena, 14B, released DROID and AgiBot checkpoints, and the paper that named "world action models".
3. One Wan2.2-5B model with LIBERO or RoboTwin leadership: LingBot-VA (LIBERO 98.5, released LIBERO-Long checkpoint) or Motus. GE-Act stands for the AgiBot line.
VPP is the representative of "video model as a one-pass feature extractor" and is the cheapest to reproduce; it is older and has no LIBERO number. The RoboCasa365 leaderboard is led by newer 2026 world-action models (Motubrain 2.0, Innata-0-WAM, WorldDreamer v5) that are not on our list and were not examined.

**Action-only references people expect:** pi0.5 (openpi) first, then GR00T N1.6 or N1.7 and OpenVLA-OFT.

### (b) Feasibility tiers for a lab with 50 to 80 GPUs

**Cheap: evaluate as released (inference only, or a small head).**
- Released policies with benchmark checkpoints: Cosmos Policy (LIBERO, RoboCasa; 6.8 GB), LingBot-VA (LIBERO-Long, RoboTwin; 18 to 24 GB), RynnVLA-002 (LIBERO), UniVLA (LIBERO, CALVIN, SIMPLER), VLA-JEPA, pi0.5-LIBERO and pi0.5-DROID, OpenVLA-OFT, GR00T N1.7 (LIBERO, DROID, SIMPLER), VPP (CALVIN), Seer (CALVIN), GR-1 (CALVIN), Motus (RoboTwin).
- Released planners: RoboJEPA at all eight sizes, V-JEPA 2-AC, JEPA-WMs, DINO-WM, LeWM, TD-MPC2. Cost per decision is the unknown: 16 seconds per action for V-JEPA 2-AC; not reported for RoboJEPA.
- DreamZero-DROID inference: possible but heavy, at least 2 GPUs and about 3 seconds per inference on H100.
- Frozen features with a small head: V-JEPA 2 and 2.1 encoders (80M to 2B), RoboJEPA predictors, VPP's svd-robot (policy stage 24 to 48 A100 GPU-hours).

**Moderate: the robot-domain stage can be re-run on a controlled subset.**
- UWM pretraining: 96 A100 GPU-hours on 2,000 DROID trajectories.
- VPP video stage: 384 to 576 A100 GPU-hours, without action labels.
- LAPA: 272 H100 GPU-hours. UniVLA: 960 A100 GPU-hours, or about 200 for a single-source subset.
- UVA: about 768 H100 GPU-hours.
- V-JEPA 2-AC style predictor (300M on under 62 hours of DROID) and JEPA-WMs predictors: steps are known, hardware is not; small enough to be plausible.
- V-JEPA Policy: action-free DROID predictor stage on eight GPUs for 100,000 updates, then 21,360 steps for LIBERO.
- RoboJEPA small sizes: by my conversion about 900 GPU-hours to reach 1e21 operations and about 9,000 to reach 1e22, so the 22M to 1B models up to the pushing threshold fit; this rests on an assumed throughput.
- Cosmos Policy fine-tuning: 3,072 H100 GPU-hours for LIBERO and 1,536 for RoboCasa. That is the whole lab for two days per run, so a few runs are possible and a grid is not.
- LingBot-VA and Motus post-training: 8 GPUs of 80 GB in the examples, hours not stated.

**Out of reach in any form.**
- All web-scale stages: V-JEPA 2 and 2.1 encoders, Cosmos-Predict, Wan, Stable Video Diffusion, LTX-Video.
- RoboJEPA at 4B and 8B (about 88,000 GPU-hours at 9.5e22 operations by my conversion); the checkpoints are released, so they can still be evaluated.
- DreamZero's robot stage on AgiBot (data unreleased, 14B model, 100K steps at batch 128); the DROID variant on a subset would be a large project of unknown cost.
- pi0.5 and GR00T pretraining; Cosmos 3 at 16B and 64B.
- Not available at all: 1X World Model, GR-2, DINO-world, V-JEPA Policy checkpoints (pending), JEPA-WAM.

### (c) Common ground

- **LIBERO and LIBERO-Plus.** Both families report them, the latent family only through policies on JEPA latents. LIBERO is saturated (96.7 to 98.7), so LIBERO-Plus is where differences show: Cosmos Policy 82.2 and GE-Act 80.3 against V-JEPA Policy 79.3 (91.5 with an action-free DROID stage) and VLA-JEPA 77.9 to 79.5. The planning-style JEPA models have no number here; getting one means adding a policy head or a goal-image protocol ourselves.
- **RoboCasa.** Cosmos Policy, UVA and UWM use the 24-task policy protocol; RoboJEPA and JEPA-WMs plan in RoboCasa kitchens on reach and push tasks; V-JEPA Policy uses the GR1 tabletop variant. Same simulator, three different protocols. The RoboCasa365 leaderboard has many world-action models and no JEPA model.
- **DROID as the shared robot-domain data.** Latent side: V-JEPA 2-AC (under 62 hours), RoboJEPA (in its mix, plus a DROID fine-tune), JEPA-WMs, V-JEPA Policy (without actions). Video side: DreamZero-DROID, Ctrl-World, UWM, Cosmos 3 Policy-DROID. Action-only: pi0.5-DROID, GR00T N1.7 DROID. A controlled subset of DROID, with or without action labels, is the one robot-domain stage both communities would accept, and RoboArena is the matching real-robot test.
- **AgiBot World.** RoboJEPA's mix (Alpha and Beta), Genie Envisioner, DreamZero-AgiBot, Cosmos-Predict2.5 multiview. Second choice after DROID.
- **Weak or one-sided.** Meta-World: VPP as a policy (50 tasks, 50 demonstrations), JEPA-WMs as a planner on two reach tasks, TD-MPC2 with reward. CALVIN, SIMPLER and RoboTwin: video and action-only families only. PushT, Wall, PointMaze, OGBench Cube: latent family only.

Evidence that bears on the plan: "released models as they exist" yields a shared number only on LIBERO-Plus (via third-party JEPA policies) and on DROID-based real-robot tests. For RoboJEPA and V-JEPA 2-AC, any LIBERO or RoboCasa policy number requires a head or protocol that we add.

---

## 8. Inconsistencies between sources

- pi0.5 on LIBERO-Plus: 85.7 (2603.22078, public checkpoint) against 80.7 (V-JEPA Policy table).
- VLA-JEPA on LIBERO-Plus: 77.9 against 79.5. JEPA-WAM: 79.2 in its own abstract against 77.9 as quoted.
- UniVLA on LIBERO-Plus: 43.9 on the benchmark README against 42.9 in 2603.22078.
- pi0 on LIBERO-Plus: 53.6 published, 69.4 when re-run by 2603.22078.
- GE-Act: the GE README lists only a CALVIN checkpoint; 2603.22078 reports a released GE-Act checkpoint on LIBERO.
- VPP data: the text counts sum to 372,764 trajectories (computed), its Table 8 says 375,192 (read).
- mimic-video backbone: "frozen" in a search summary of the paper, "finetunes the video model backbone" on the project page.
- DreamZero speed: 0.6 seconds per inference on GB200 in the README, 150 ms per chunk for the one-step variant in the paper; these describe different variants.

## 9. Not verified

- Citation counts and adoption. "Representative" rests on leaderboard position, independent re-evaluation and release status, not on counted citations.
- The official RoboArena leaderboard; current standing of Cosmos 3 and of any GR00T successor on it.
- Robot-stage hardware for V-JEPA 2-AC, RoboJEPA, JEPA-WMs, V-JEPA Policy, DreamZero, LingBot-VA, Motus, Genie Envisioner.
- The throughput used to convert RoboJEPA's operation counts to GPU-hours is my assumption.
- Whether the released checkpoints load and reproduce the reported numbers; nothing was run.
- The new names on the RoboCasa365 leaderboard (Motubrain 2.0, Innata-0-WAM, WorldDreamer, LoopWAM, PatchWAM, ProWAM, ABot-M0.5) and Fast-WAM, Light-WAM, ImageWAM, World Pilot, GigaWorld-Policy: seen in tables or snippets only.
- GR-2, Moto, AdaWorld, SmolVLA results, DreamerV3 control details, pi0.5 pretraining details: from memory.
- The last 6,000 to 47,000 characters of the five long arXiv pages (appendices) were not read.
- All "read" facts passed through an extraction step; numbers in tables may carry extraction errors and should be checked against the page before they are cited in a paper.
