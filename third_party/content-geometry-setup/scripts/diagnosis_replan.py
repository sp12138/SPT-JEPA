"""Write (and with --submit, submit with sbatch) the planning jobs of the paper protocol on PushT.

One job script per trained model. The script runs `plan.py` three times at once on one GPU, once per planning
seed (5001, 5002, 5003). Each seed draws 50 start/goal pairs from the held-out recordings (the DINO-WM
`val` split), so a model is scored on 150 episodes. The planner follows the paper: CEM with 200 samples, 30 kept
and 30 rounds, horizon 5 model steps, a new plan at every model step (`+replan_every=1`), a budget of 20 model
steps, actions bounded at 4 standard deviations, and the final-step cost for the first rounds followed by the
2^t weighted cost (`staged_cost`).

  python scripts/diagnosis_replan.py --root <ckpt_base_path> --cells floor_s1,full_s1 [--submit]

`<ckpt_base_path>/outputs/<cell>` is the run directory that train.py wrote (`hydra.run.dir`). Planning results
go to `<ckpt_base_path>/outputs/<cell>/planning_paper_seed<seed>/` and the job scripts and their console logs to
`<ckpt_base_path>/jobs/`. Without --submit the scripts are only written; run one with `bash` on a machine with
a GPU. With --submit each script is given to sbatch (this is an example launcher for SLURM clusters): add the
flags of your site with --sbatch-args, for example
  --sbatch-args="--account=<ACCOUNT> --partition=<PARTITION> --qos=<QOS>"
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEEDS = (5001, 5002, 5003)
# the planner of the paper protocol, as overrides of conf/plan_lewm.yaml
PAPER_PLANNER = ["planner.sub_planner.num_samples=200", "planner.sub_planner.topk=30",
                 "planner.sub_planner.opt_steps=30", "+replan_every=1", "planner.max_iter=20",
                 "+planner.sub_planner.action_bound=4", "+planner.sub_planner.staged_cost=true",
                 "planner.sub_planner.stable_ties=true", "goal_H=5", "n_evals=50"]


def write_jobs(args):
    """One job script per cell: three planning seeds as three processes on one GPU (the planner is a sequential
    loop over goals and leaves the GPU mostly idle)."""
    root = args.root.resolve()
    jobs = root / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    for cell in args.cells.split(","):
        lines = ["#!/usr/bin/env bash", "set -uo pipefail",
                 ': "${DATASET_DIR:?set DATASET_DIR to the folder that contains pusht_noise/}"',
                 "export WANDB_MODE=${WANDB_MODE:-offline} SDL_VIDEODRIVER=dummy",
                 f"cd {shlex.quote(str(args.code))}", "pids=()"]
        for seed in SEEDS:
            run_dir = root / "outputs" / cell / f"planning_paper_seed{seed}"
            cmd = [args.python, "plan.py", "--config-name", "plan_lewm.yaml", f"ckpt_base_path={root}",
                   f"model_name={cell}", "model_epoch=latest", f"seed={seed}", "goal_source=dset",
                   f"hydra.run.dir={run_dir}", *PAPER_PLANNER]
            console = jobs / f"{cell}_plan_{seed}.out"
            lines += [f"{shlex.join(cmd)} > {shlex.quote(str(console))} 2>&1 &", "pids+=($!)"]
        lines += ["rc=0", 'for pid in "${pids[@]}"; do wait $pid || rc=1; done', "exit $rc"]
        script = jobs / f"{cell}_plan.sh"
        script.write_text("\n".join(lines) + "\n")
        if args.submit:
            flags = ["--parsable", "--gres=gpu:1", "--cpus-per-task=24", "--mem=160G", "--nodes=1", "--ntasks=1",
                     "--time=04:00:00", "--no-requeue", f"--job-name=plan_{cell}",
                     f"--output={jobs}/{cell}_plan_%j.log", *shlex.split(args.sbatch_args)]
            print(cell, subprocess.check_output(["sbatch", *flags, str(script)], text=True).strip())
        else:
            print("wrote", script)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="ckpt_base_path of the training runs")
    p.add_argument("--cells", required=True, help="comma-separated run names under <root>/outputs/")
    p.add_argument("--code", type=Path, default=REPO, help="directory that holds plan.py (default: this copy)")
    p.add_argument("--python", default=sys.executable, help="python of the training environment")
    p.add_argument("--sbatch-args", default="", help="extra sbatch flags of your site, as one quoted string")
    p.add_argument("--submit", action="store_true", help="give the scripts to sbatch instead of only writing them")
    write_jobs(p.parse_args())


if __name__ == "__main__":
    main()
