# Changes relative to the source

This file lists every edit made to a copied file: the file, what changed, and why. Each copied file that is not
listed here is byte-identical to the source at the commit named in `README.md` (checked by comparing every file with
its committed version). `LICENSE`, `NOTICE` and `lpwm_swm/NOTICE` are unchanged. `README.md` and `CHANGES.md` are
new files, not copies.

Three kinds of reasons recur:
- **internal reference**: a comment or docstring pointed to an internal hand-off, report, proposal or diagnosis item
  that is not part of this copy;
- **cluster**: a SLURM account, partition or QOS name, a cluster GPU type, a fixed interpreter or data path, or a
  check that required a live allocation of the original cluster;
- **absent file**: a pointer to a script or configuration that is not part of this copy.

No edit changes what training or planning computes for the two reproduction rows. The composed configurations of
both rows and of the planning config were compared key by key with the source: the only difference is the
`hydra.launcher` block listed below, which is used only with `--multirun`.

## Configuration

| File | What | Why |
| --- | --- | --- |
| `conf/train_paper_faithful.yaml` | First header line reworded (internal hand-off reference removed, arXiv number added). The rest of the header, which lists the settings given by the paper and the guesses, is unchanged. | internal reference |
| `conf/train_residual_reconcile.yaml` | Header comment reworded to describe the config ("residual-update parent config") instead of a campaign manifest. | internal reference |
| `conf/train.yaml`, `conf/train_isdelta.yaml` | `hydra.launcher.gres` `"gpu:h100:1"` changed to `"gpu:1"`. | cluster |
| `conf/plan.yaml`, `conf/plan_lewm.yaml` | `hydra.launcher.gres` `"gpu:h100:1"` changed to `"gpu:1"`; `hydra.launcher.qos` (it named a QOS of the original cluster) changed to `null`. Set `hydra.launcher.account`, `.partition` and `.qos` on the command line if you use `--multirun` on SLURM. | cluster |
| `conf/train_isdelta.yaml` | Comment pointing to `scripts/reproduce_pusht.sh` removed. | absent file |

## Entry points and models

| File | What | Why |
| --- | --- | --- |
| `train.py` | One comment about the optional `sstab` config node no longer points to `conf/train_sstab.yaml`. | absent file |
| `plan.py` | Docstring of `ranking_test` no longer cites an internal diagnosis item. | internal reference |
| `models/paper_faithful.py` | Module docstring: references to an internal hand-off and to an internal report removed; arXiv number added. The `[guess]` markers are unchanged. | internal reference |
| `models/sparse_stabilization.py` | Module docstring no longer cites an internal proposal; a docstring no longer points to `conf/train_sstab.yaml`. | internal reference, absent file |
| `models/visual_world_model.py` | Comment on `pred_loss` no longer cites an internal document. | internal reference |
| `planning/cem.py` | Comment on `staged_cost`: "Guess from the lab's earlier code" replaced by "The paper does not give the switch point; guess". | refers to people outside the copy |
| `planning/mpc.py` | Comment on `audit` no longer cites an internal diagnosis item. | internal reference |

## Scripts

| File | What | Why |
| --- | --- | --- |
| `scripts/diagnosis_replan.py` | Rewritten as the planning launcher of the paper protocol. Kept: the planner overrides (list `PAPER_PLANNER`, the old `FAITHFUL`), the planning seeds 5001 to 5003, one job script per trained model that runs the three seeds as parallel processes on one GPU. Removed: the re-planning settings, model locations and goal panel of other diagnosis runs, the `--lowprio` option, the `slurm_allocation.sh` allocation check, `unset PYTHONHOME PYTHONPATH`, the fixed interpreter path (now `--python`, default the current interpreter), the fixed data path (now `$DATASET_DIR` is required), and the SLURM account, QOS and partition names (now `--sbatch-args`). Options renamed: `--faithful-root` to `--root`. Job scripts are `<root>/jobs/<cell>_plan.sh`; results go to `planning_paper_seed<seed>` (was `planning_paper_v2_seed<seed>`). | cluster |
| `scripts/prepare_pusht_data.py` | Download, SHA-256 check, unpacking and layout check unchanged. Removed: the requirement of a live SLURM allocation and its ownership check (function `allocation()`, now `run_context()` with host and interpreter only), `getpass`, `subprocess`, the git revision in the record, the SLURM account and partition in the record. Changed: `--repo` replaced by `--output-dir` (default `$DATASET_DIR`), so the data go to `<output-dir>/pusht_noise` (was `<repo>/datasets/original/dino_wm/pusht_noise`), scratch folder `<output-dir>/.download`, record `<output-dir>/data_setup.json`; extraction folder named by process id; User-Agent string renamed (it contained the source repository's name); docstring with usage; `--help` keeps line breaks. | cluster |
| `scripts/check_paper_faithful.py` | Docstring no longer cites an internal diagnosis; the fallback `DATASET_DIR` is `<repo>/data` instead of the project's data layout (the checks read no data). | internal reference, cluster |

Twelve campaign scripts of other experiments were copied first and then removed (`baseline_reconciliation_*.py`,
`maskdelta_*.py`, `run_maskdelta_diagnostics.py`, `calibrate_maskdelta_scale.py`, `prepare_maskdelta_panels.py`).
`train.py` and `plan.py` import them only inside three options that are off for the two rows (see `README.md`);
those code paths are left as they are and stop with an import error if switched on.

## Environment setup

| File | What | Why |
| --- | --- | --- |
| `setup/README.md` | Rewritten for any machine. Removed: the `sbatch` command with the original account, partition and QOS names, the original output folder, and the instructions for another experiment's configuration (`train_maskdelta.yaml`, `WAIT_FOR_MASKDELTA_CHECKS`). Added: plain `uv` install commands, what `check_lpwm_env.py` does, a `train_paper_faithful.yaml` example. The notes on the pinned Python, torch, Decord, setuptools and OpenCV versions are kept. | cluster |
| `setup/prepare_lpwm_env.sh` | The SLURM job checks run only inside a SLURM job, so the script also runs from a shell; the job id in file names is `local` outside SLURM; the default output folder is `<repo>/setup_output`; removed the `git rev-parse HEAD` and `git diff` records of the project repository, the `scontrol` record outside SLURM, and the optional `WAIT_FOR_MASKDELTA_CHECKS` block that ran a script of another experiment; header comment rewritten. Environment creation, lock sync, `uv pip check` with its single accepted Decord diagnostic, freeze and the call of `check_lpwm_env.py` are unchanged. | cluster, absent file |
| `setup/check_lpwm_env.py` | The assertion that the interpreter lives in `<repo>/.venv-lpwm` was removed; the assertions that Python is 3.10 and that torch and torchvision are 2.3.0 and 0.18.0 are now warnings. `models.paper_faithful` added to the modules that are imported. The video-decode check reads `$DATASET_DIR/pusht_noise` (was the project's `datasets/original/dino_wm/pusht_noise`) and is skipped when the videos are absent. The configuration check composes the two rows of `train_paper_faithful` instead of the three arms of another experiment's configuration. The git revision is read by a new function `source_revision()` that returns null outside a git checkout. | cluster, absent file |

## Files that were not copied (not edits)

Not copied: `docs/`, `frontier/`, `CLAUDE.md`, `assets/`, `.gitignore`, `.cursorignore`, results, plan outputs,
caches, data, checkpoints and logs; the configurations of other experiments; the scripts of other experiments
(including `train.sh`, `plan.sh`, `reproduce_pusht.sh` and the sweep launchers, which target the upstream LpWM
configurations and cannot pass the overrides of the two rows); `datasets/sprites_dset.py`; `scripts/slurm_allocation.sh`
and `scripts/submit_maskdelta.sh`; the twelve campaign scripts named above.
