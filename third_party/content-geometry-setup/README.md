# Content-and-geometry world model on PushT: a runnable reproduction

## What this is

This folder is a self-contained copy of code that reproduces the "content-and-geometry" world model of Ren et al.
2026 ("The Content-Geometry Tradeoff in World Models", arXiv 2611.35007) on the PushT task. Ren et al. released no
code, so the model was re-implemented from the paper's description; whatever the paper leaves open is a documented
guess (next section).

The code is built on the public LpWM code (https://github.com/YilunKuang/lpworldmodel, arXiv 2608.22764, MIT
licence), which is itself derived from DINO-WM (MIT). A world model is trained from scratch on DINO-WM's public
PushT recordings, and plans are made with CEM (a sampling-based optimizer) inside a receding-horizon loop (MPC).

Two training rows are reproduced. In both, an encoder turns each video frame into a 128-number representation, and
a transformer predictor predicts the next frame's representation from the last three frames and their actions. The
target is the encoder's own representation of the next frame (no stop-gradient, no moving-average encoder), and a
variance floor (called SVReg here) keeps the representation spread out: a penalty that is zero once the standard
deviation of the representation along random directions is at least 1.

- **floor only**: the setup above. The predictor outputs the next representation directly.
- **full method**: floor only plus two changes. The predictor outputs a change that is added to the current
  representation, scaled by a learned per-dimension gate that starts at 0.1 (residual prediction); and a slowness
  loss acts on the last 1/8 of the representation (16 of 128 numbers), asking those numbers to change slowly
  between frames.

Everything runs with plain `python` commands on one GPU machine. Some scripts are SLURM examples and say so.

## Settings: given by the paper and guessed

Training settings come from the header of `conf/train_paper_faithful.yaml`; planning settings from the notes of the
reproduction and the comments in `planning/cem.py`.

Given by the paper:
- encoder: ResNet with 5 blocks, GroupNorm and GeM pooling; representation size 128
- predictor: depth 6, with the 10-number action embedding concatenated to the representation
- predictor learning rate 5e-4 (AdamW), encoder learning rate 1e-4 (Adam), batch size 32, 50,000 updates
- target representation attached (no stop-gradient), variance floor weight 100
- slow channels: the last 1/8 of the representation (16 numbers)
- gate initial value 0.1
- planning: CEM with 200 samples, 30 kept, 30 rounds, horizon 5 model steps, a new plan at every model step,
  actions bounded at 4 standard deviations, the cost of the final predicted step in the early rounds and a weighted
  cost over the steps afterwards

Guessed (the paper does not say):
- output LayerNorm on the encoder and on the predictor
- the loss is averaged over elements
- a window of 3 history frames plus the frame to predict
- the variance floor is computed over all frames of the batch with 1,024 fresh random directions per update
- the gate is a plain learned parameter
- further guesses are marked `[guess]` in `models/paper_faithful.py`: ResNet widths 32, 64, 128, 256, 512 and
  kernels, the Linear-GELU-Linear head, GeM exponent starting at 1, predictor width 138 (128 + 10), 6 heads, MLP
  ratio 4, final LayerNorm
- in `planning/cem.py`: where the cost switches from final-step to weighted (after the first 4 rounds) and the
  weights (2^t for step t); and the paper's planning budget of "100" is read as environment steps, which is 20
  model steps at frameskip 5

No setting was tuned: each row was run once per training seed with the settings above.

## What is in this folder

| Path | Contents |
| --- | --- |
| `train.py`, `plan.py` | the two Hydra entry points: train a world model, plan with it |
| `conf/` | the Hydra configuration tree; `train_paper_faithful.yaml` is the reproduction, `plan_lewm.yaml` the planning config |
| `models/` | `paper_faithful.py` (encoder and predictor of the reproduction), `infojepa_modules.py` (SVReg, gated predictor), `visual_world_model.py` (losses, rollout) |
| `planning/` | CEM and MPC planners, cost, evaluator |
| `env/`, `datasets/` | the PushT simulator and the DINO-WM data loader (the Wall task of DINO-WM is also there, unused here) |
| `scripts/` | `check_paper_faithful.py` (CPU checks), `prepare_pusht_data.py` (data download), `diagnosis_replan.py` (planning launcher of the paper protocol, SLURM example; the file name is historical) |
| `setup/` | pinned environment, setup script (SLURM-capable), environment check |
| `lpwm_swm/` | the upstream LpWM code for OGBench Cube and Piecewise on stable-worldmodel, with its own README and environment (needed later for Cube) |
| `LICENSE`, `NOTICE`, `lpwm_swm/NOTICE` | licence and third-party attribution, unchanged |
| `CHANGES.md` | every edit made to a copied file |

The training code also contains optional features from other experiments (learned update masks, sparse
stabilization terms, a run-control harness). The two rows use none of them.

Three options of the entry points belong to a campaign harness of other experiments whose scripts are not part
of this copy: `training.run_control.enabled=true` (off in `train_paper_faithful.yaml`), `final_diagnostics=true`
(off by default) and `plan.py checkpoint_path=...` (off by default). The two rows use none of them; switching one on
stops with an import error.

## Installation

The runs used Python 3.10, torch 2.3.0 and torchvision 0.18.0 (CUDA 12.1 wheels) on NVIDIA H200 GPUs. From the
folder that holds this README:

```bash
uv venv --python 3.10 .venv-lpwm
uv pip sync setup/requirements-lpwm.lock --python .venv-lpwm/bin/python \
  --build-constraints setup/build-constraints-lpwm.txt
source .venv-lpwm/bin/activate
python scripts/check_paper_faithful.py       # CPU, about 10 seconds; it reports "Ran 5 tests" and "OK"
```

`setup/README.md` explains the pins and the optional `setup/prepare_lpwm_env.sh` (same steps plus checks; it also
runs as a SLURM batch job). `environment.yaml` is the upstream conda environment (Python 3.9); it was not used for
the reported runs.

Environment variables used below:

```bash
export DATASET_DIR=/path/to/data     # the folder that contains pusht_noise/ (next section)
export CKPT_BASE=/path/to/runs       # training and planning outputs go under $CKPT_BASE/outputs/
export WANDB_MODE=offline            # train.py and plan.py start Weights & Biases; offline needs no login
export SDL_VIDEODRIVER=dummy         # headless rendering of the PushT simulator
```

## Data

The data are DINO-WM's public PushT recordings (`pusht_noise`, licence CC BY 4.0; project page
https://osf.io/bmw48/). `scripts/prepare_pusht_data.py` downloads the pinned archive (2.8 GB), checks its SHA-256,
unpacks it and checks the layout:

```bash
python scripts/prepare_pusht_data.py          # writes $DATASET_DIR/pusht_noise/{train,val}/...
```

Each split holds `states.pth`, `rel_actions.pth`, `velocities.pth`, `seq_lengths.pkl` and `obses/episode_NNN.mp4`.
There are 18,685 training episodes and 21 validation episodes. Training uses `train`; the start and goal of every
planning episode are drawn from `val`, which the model never saw.

## Train the two rows

One run takes about 1 h 55 min on one GPU: 50,000 updates at about 7.3 updates per second, with 16 data-loader
workers (`env.num_workers=16` in `conf/env/pusht.yaml`; lower it on a small machine). The original runs were given
16 CPU cores and 128 GB of host memory (the allocation, not a measured need). They also set `MASTER_ADDR=127.0.0.1`
and a random `MASTER_PORT` before starting; keep that if accelerate complains about a distributed setup. The
encoder has about 5.0 M parameters and the predictor about 1.4 M.

Floor only (`residual=false`), training seed 1:

```bash
python train.py --config-name train_paper_faithful.yaml \
  residual=false training.seed=1 \
  ckpt_base_path=$CKPT_BASE hydra.run.dir=$CKPT_BASE/outputs/floor_s1
```

Full method (`residual=true`, gate 0.1, slowness weight 0.01), training seed 1:

```bash
python train.py --config-name train_paper_faithful.yaml \
  residual=true +predictor.output_gate_init=0.1 +slow_weight=0.01 training.seed=1 \
  ckpt_base_path=$CKPT_BASE hydra.run.dir=$CKPT_BASE/outputs/full_s1
```

Slowness weight 1 was run as well: replace `+slow_weight=0.01` by `+slow_weight=1`. The reported results use
training seeds 1 and 2 for each row.

## Plan with each row (the paper's protocol)

Protocol: each of three planning seeds (5001, 5002, 5003) draws 50 start/goal pairs from the held-out `val`
recordings, so a model is scored on 150 episodes. A start is a frame of a recording; its goal is the state reached
5 model steps (25 simulator steps) later by replaying the recording's own actions in the simulator. The planner
replans at every model step (`+replan_every=1`) for at most 20 model steps (100 simulator steps). An episode counts
as a success if the goal (agent and block positions together within 20 pixels, block angle within 20 degrees) is
reached at the end of any of those steps. Actions are bounded at 4 standard deviations (`action_bound=4`), and the
cost is the final-step cost in the first rounds and the weighted cost afterwards (`staged_cost=true`).

One planning seed, for the run `floor_s1` (use `full_s1` for the other row):

```bash
python plan.py --config-name plan_lewm.yaml \
  ckpt_base_path=$CKPT_BASE model_name=floor_s1 model_epoch=latest \
  seed=5001 goal_source=dset goal_H=5 n_evals=50 \
  hydra.run.dir=$CKPT_BASE/outputs/floor_s1/planning_paper_seed5001 \
  planner.sub_planner.num_samples=200 planner.sub_planner.topk=30 planner.sub_planner.opt_steps=30 \
  +replan_every=1 planner.max_iter=20 \
  +planner.sub_planner.action_bound=4 +planner.sub_planner.staged_cost=true \
  planner.sub_planner.stable_ties=true
```

The same with `seed=5002` and `seed=5003` (and the matching `hydra.run.dir`) completes the protocol. The three
seeds can run at the same time on one GPU: the planner mostly waits for the simulator (150 simulator processes; the
original job was given 24 CPU cores and 160 GB of host memory). All three take about 30 minutes together.
`scripts/diagnosis_replan.py` writes one job script per model that does exactly this; with `--submit` it hands the
script to `sbatch` (a SLURM example; the flags of your site go in `--sbatch-args`):

```bash
python scripts/diagnosis_replan.py --root $CKPT_BASE --cells floor_s1,full_s1 [--submit --sbatch-args="--account=<ACCOUNT> --partition=<PARTITION> --qos=<QOS>"]
```

Together, training and planning cost about 2.4 GPU-hours per run (measured on the original runs).

`plan.py` reads `$CKPT_BASE/outputs/<model_name>/hydra.yaml`, the configuration saved at training time, with
`$DATASET_DIR` already resolved. If you plan on a machine where the data live elsewhere, edit
`env.dataset.data_path` in that file.

## Where outputs and success rates are written

Training writes into `hydra.run.dir` (`$CKPT_BASE/outputs/<run>`): `checkpoints/model_latest.pth` (the final model,
about 400 MB; `plan.py` loads it), `checkpoints/model_1.pth`, `checkpoints/step_{0,1000,3000,10000,30000,50000}.pth`,
`hydra.yaml` (the resolved configuration), `metrics.jsonl`, `train.log`, `rollout_plots/` and `wandb/`. A finished
run ends with a log line like `Epoch 1  Training loss: 0.1445  Validation loss: 0.0125` (floor only, seed 1).

Planning writes into `<run>/planning_paper_seed<seed>/`: `logs.json` (its last line holds
`final_eval/success_rate`, a fraction out of 50), `final_eval_episodes.json` (success, start, goal and final state of
every episode), `goal_panel.json` and `plan_targets.pkl` (the 50 start/goal pairs), and pictures and gifs of the
episodes. The success rate of a run is the sum over the three seeds:

```bash
python - $CKPT_BASE/outputs/floor_s1 <<'EOF'
import json, sys
run = sys.argv[1]
n = k = 0
for seed in (5001, 5002, 5003):
    d = json.load(open(f"{run}/planning_paper_seed{seed}/final_eval_episodes.json"))
    k += sum(e["success"] for e in d["episodes"])
    n += len(d["episodes"])
print(f"{k}/{n} = {100 * k / n:.1f}%")
EOF
```

## Results so far

PushT, two training seeds per row, 150 planning episodes per run, the planning protocol above. "Paper" is the value
reported by Ren et al. (mean +/- the spread they report).

| Row | Ours, seed 1 / seed 2 | Ours, mean | Paper |
| --- | --- | --- | --- |
| floor only | 72.0% (108 of 150) / 60.0% (90 of 150) | 66.0% | 75.0 +/- 8.6 |
| full method, slowness 0.01 | 87.3% (131) / 80.0% (120) | 83.7% | 87.3 +/- 3.8 |
| full method, slowness 1 | 88.0% (132) / 78.7% (118) | 83.3% | 87.3 +/- 3.8 |

The full method lands inside the paper's spread (83.5 to 91.1) at slowness 0.01 and at its lower edge at slowness 1.
Floor only lands at the lower edge of its spread (66.4 to 83.6), 0.4 points below it. The full method is 17 to 18
points above floor only (paper: about 12). The slowness weight makes no difference to planning here. Other planning
seeds move a run's total by a few episodes of 150 (up to 6 in earlier tests with other models).

The counts were re-derived from the per-episode files of the original runs. The paper's analysis numbers (how well the
representation reads out the block and agent positions, geometry measures) were measured with scripts that are not
part of this copy; only the planning success rates can be reproduced with what is here.

## Not reproduced yet

- OGBench Cube and the maze tasks of the paper. `lpwm_swm/` holds the upstream LpWM setup for OGBench Cube and for
  the Piecewise task on stable-worldmodel (its own environment file and README; run it from inside that folder).
  It has none of the content-and-geometry parts: no variance floor, no residual gate, no slowness loss. These are
  implemented only in the top-level code (`SVReg` and the gated predictor in `models/infojepa_modules.py`, the
  residual forward pass and `slowness_loss` in `models/visual_world_model.py`, encoder and predictor in
  `models/paper_faithful.py`) and would have to be ported. There is no maze task anywhere in this copy.
- Tuning: no setting was tuned, and only two training seeds were run per row.

## What was checked on this copy

While this copy was prepared (CPU only, nothing trained): the two rows and the planning config compose with Hydra
to the same values as in the original code (checked key by key; the only difference is the SLURM `hydra.launcher`
block, see `CHANGES.md`); `python train.py --config-name train_paper_faithful.yaml --cfg job` and the `plan.py`
command above (with `--cfg job`) print the expected settings; `scripts/check_paper_faithful.py` passes (5 tests);
`setup/check_lpwm_env.py` passes its imports, configuration and checkpoint checks; `scripts/prepare_pusht_data.py`
runs through checksum, unpacking and layout checks on a tiny fake archive; `scripts/diagnosis_replan.py` writes job
scripts whose planning commands equal the ones above; every in-repository module that a file imports is present.
Not run in this copy: training, planning and the real data download. The commands above are the ones used for the
reported results, taken from the job scripts that produced them (only folder names differ).

## Licences and attribution

MIT licence (`LICENSE`), with third-party notices in `NOTICE` and `lpwm_swm/NOTICE`: DINO-WM, le-wm and
stable-worldmodel. The PushT data are DINO-WM's, under CC BY 4.0. If you use the LpWM code, cite LpWM (arXiv
2608.22764); the reproduced model is Ren et al. 2026 (arXiv 2611.35007).

Copied from the project's working repository at commit 1455dce36460dc1f1f58a38bf69ca280398e260f on 2026-12-07; unchanged except where listed in CHANGES.md.
