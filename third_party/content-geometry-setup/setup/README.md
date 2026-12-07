# Reproducible LpWM environment

The reproduction runs used Python 3.10, torch 2.3.0 and torchvision 0.18.0 (the CUDA 12.1 PyTorch wheel, on
NVIDIA H200 GPUs). These versions retain the repository's original full-module checkpoint loading behavior.
`requirements-lpwm.in` contains the relevant pinned dependencies from `environment.yaml`, plus explicit
compatible versions of NumPy and the image IO dependencies. It covers the actual scratch-ViT and ResNet PushT
training and planning imports. It does not reproduce unrelated notebook or optional pretrained-model packages
from the larger environment file. `requirements-lpwm.lock` is its fully resolved form, compiled with `uv`.

Install with [uv](https://docs.astral.sh/uv/) from the repository root:

```bash
uv venv --python 3.10 .venv-lpwm
uv pip sync setup/requirements-lpwm.lock --python .venv-lpwm/bin/python \
  --build-constraints setup/build-constraints-lpwm.txt
source .venv-lpwm/bin/activate
python setup/check_lpwm_env.py <output_dir>      # optional checks, see below
```

`prepare_lpwm_env.sh` runs the same steps and the checks in one go (`bash setup/prepare_lpwm_env.sh
[output_dir]`). It also works as a CPU-only SLURM batch job: submit it with `sbatch` from the repository root and
add the flags of your site (account, partition and QOS are placeholders for you to fill in). Inside a SLURM job
it first checks that the job is running on the current host. The first run compiles the input requirements into
`requirements-lpwm.lock` only if that file is missing; set `REGENERATE_LOCK=1` to refresh it on purpose.

`check_lpwm_env.py` imports the real train and plan modules, composes the Hydra configurations of the two
reproduction rows and of the planning configuration, round-trips a whole-module checkpoint, and records the
installed versions in `<output_dir>/environment.json`. If `$DATASET_DIR/pusht_noise` exists it also decodes three
frames from the first video of each split (set `LPWM_DECODE_DATA_ROOT` to use another copy of `pusht_noise`).
It never constructs a training dataset or starts training. A CPU-only job cannot validate GPU execution.

The published Decord 0.6.0 Linux wheel has conflicting filename and internal platform tags, documented in
[upstream issue 356](https://github.com/dmlc/decord/issues/356). The setup script accepts only that single exact
`uv pip check` diagnostic, keeps the original wheel unchanged, and requires native video decoding plus the torch
bridge to pass. Any other package compatibility error remains fatal. Setuptools is pinned because the original
wandb package requires `pkg_resources`. OpenCV uses the headless distribution of the original 4.6.0.66 version
because compute nodes often do not provide GUI libraries such as `libGL.so.1`.

Use this environment explicitly in later jobs:

```bash
source .venv-lpwm/bin/activate
python train.py --config-name train_paper_faithful.yaml --cfg job
```

(`--cfg job` prints the composed configuration and exits; it does not train.)
