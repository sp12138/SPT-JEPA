"""Run the original PushT simulator, registered resets, image goals and success predicate."""
from pathlib import Path
import json,os,sys,subprocess
ROOT=Path.cwd()
RUN=ROOT/"runs/visual_dynamics_20261209"
REF=ROOT/"runs/general_rgb_20261201/dec8-push-goal"
UP=ROOT/"sources/stable-worldmodel"

def main(tag,step,mode,panel,repeat):
    ck=RUN/"models"/tag/f"step-{step}"
    cfg=json.loads((ck/"ready.json").read_text())
    out=RUN/"scores"/tag/str(step)/mode/f"push-{panel}-replan{repeat}"
    out.mkdir(exist_ok=True,parents=True)
    manifest=REF/"planning-panels/locked.json"
    cases=json.loads(manifest.read_text())[str(panel)];n=len(cases[0])
    if (out/"metrics.json").exists():return
    local=Path(__file__).resolve().parent
    alias=out/"policy";alias.mkdir(exist_ok=True)
    conf=alias/"config.json"
    payload=dict(_target_="world.World",width=cfg["width"])
    if conf.exists():assert json.loads(conf.read_text())==payload
    else:conf.write_text(json.dumps(payload))
    w=alias/"weights.pt"
    if not w.exists():w.symlink_to((ck/"weights.pt").resolve(strict=True))
    assert w.resolve()==(ck/"weights.pt").resolve()
    env=dict(os.environ,ASJEPA_UPSTREAM=str(UP),ASJEPA_PLANNER_OUTPUT=str(out),ASJEPA_PLANNER_SPLIT="heldout",
        ASJEPA_PLANNER_SEED=str(panel),ASJEPA_TEST_EPISODES=str(ROOT/"data/pusht/test_episodes.npy"),SPT_PUSH_MANIFEST=str(manifest),
        SPT_VISUAL_CK=str(ck),SPT_VISUAL_MODE=mode,STABLEWM_HOME=str(REF/"cache"),HYDRA_FULL_ERROR="1",
        PYTHONPATH=os.pathsep.join([str(local),str(ROOT/"code"),str(ROOT/"environments/overlay"),str(UP)]))
    confdir=UP/"scripts/plan/config"
    cmd=[sys.executable,"-Bu",str(ROOT/"runs/general_rgb_20261201/wave-plan-eval-v1/fast_confirm.py"),
         "policy="+str(alias),"+cache_dir="+str(REF/"cache"),f"eval.num_eval={n}",f"seed={panel}","+plan_config.history_len=3",
         f"plan_config.receding_horizon={repeat}","bf16=false","compile=false",f"hydra.run.dir={out}/hydra",f"world.num_envs={n}",
         "solver._target_=solver.VisualSolver","--config-path",str(confdir)]
    with (out/"native.log").open("ab") as log:subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((out/"metrics.json").read_text());assert [result["episodes"],result["start_steps"]]==cases
    print(tag,step,mode,panel,repeat,sum(result["metrics"]["episode_successes"]),n,flush=True)
if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
