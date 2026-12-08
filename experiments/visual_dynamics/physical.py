"""Physical scoring adapters. Only current RGB, goal RGB and actuator width reach the planner."""
import argparse,json,os,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from world import World
from planning import Planner,bank
ROOT=Path.cwd()
RUN=ROOT/"runs/visual_dynamics_20261209"
OLD=ROOT/"runs/weak_prior_three_tasks_20261208"
GEO=ROOT/"runs/geometry_paper_compare"
sys.path[:0]=[str(OLD/"physical-v1"),str(GEO/"normwave-dec3-v2")]
from scene_eval import make_environment,close_environment,pixels,physics_state,rgb_replay_check

def image(x):
    return cv2.resize(np.asarray(x),(64,64),interpolation=cv2.INTER_AREA)
def encode(m,images):
    return m.observe(torch.from_numpy(np.stack([image(x) for x in images])).cuda().permute(0,3,1,2))
class RobotCase:
    def __init__(self,path):
        task,_,sid=path.stem.rpartition("-seed")
        with np.load(path) as case:
            self.env,initial,_=make_environment(task,int(sid),case["rand_vec"])
            assert np.array_equal(initial,case["initial_state"])
            assert all(np.array_equal(v,case["initial_physics_"+k]) for k,v in physics_state(self.env).items())
            assert rgb_replay_check(case["initial"],pixels(self.env))["passed"]
            self.first=case["initial"].copy();self.target=case["goal"].copy()
    def start(self):return self.first
    def goal(self):return self.target
    def action(self,a):
        _,_,_,_,info=self.env.step(a)
        return bool(info["success"])
    def read(self):return pixels(self.env)
    def close(self):close_environment(self.env)

class CrossingCase:
    def __init__(self,entry):
        from physical_cases import RoomCase
        self.case=RoomCase(entry)
    def start(self):return self.case.start()
    def goal(self):return self.case.goal()
    def action(self,a):
        _,success=self.case.step(a);return success
    def read(self):return self.case.env.render()
    def close(self):self.case.close()

def registry(task,panel,count):
    if task=="room":
        rows=json.loads((GEO/"panels"/f"tworoom-{panel}.json").read_text())[:count]
        return [(f"{r['episode']}-{r['start_step']}",r) for r in rows],CrossingCase,2,100
    if panel=="dev":src=ROOT/"runs/cross_control_20261204/natural-control/response-prospective/photos/left"
    elif panel=="previous":src=OLD/"fresh-physical/left"
    else:src=RUN/"panels"/panel/"left"
    groups={}
    for p in sorted(src.glob("*.npz")):groups.setdefault(p.stem.rpartition("-seed")[0],[]).append(p)
    assert len(groups)==6 and min(map(len,groups.values()))>=count
    return [(ps[j].stem,ps[j]) for j in range(count) for ps in groups.values()],RobotCase,4,500

@torch.inference_mode()
def run(args):
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.set_float32_matmul_precision("high")
    ck=RUN/"models"/args.tag/f"step-{args.step}"
    cfg=json.loads((ck/"ready.json").read_text())
    model=World(cfg["width"]).cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(ck/"weights.pt",map_location="cpu",weights_only=True))
    atlas=bank(RUN/"cache",args.mode=="metric-play") if args.mode.startswith("metric") else None
    reg,build,dims,budget=registry(args.task,args.panel,args.count)
    out=RUN/"scores"/args.tag/str(args.step)/args.mode/(args.task+"-"+args.panel);out.mkdir(parents=True,exist_ok=True)
    todo=[(key,item) for key,item in reg[args.lane::args.lanes] if not (out/(key+".json")).is_file()]
    for begin in range(0,len(todo),4):
        group=todo[begin:begin+4];environments=[]
        try:
            for _,item in group:environments.append(build(item))
            raw=[e.start() for e in environments];target=encode(model,[e.goal() for e in environments])
            ctrl=Planner(model,encode(model,raw),target,atlas,dims,args.mode)
            hits=[0]*len(group)
            for tick in range(0,budget,5):
                if all(hits):break
                act=ctrl.choose(encode(model,raw)).cpu().numpy()
                for i,e in enumerate(environments):
                    if hits[i]:continue
                    for j in range(5):
                        if e.action(act[i,:dims]):
                            hits[i]=tick+j+1;break
                    if not hits[i]:raw[i]=e.read()
            for (key,item),at in zip(group,hits):
                dest=out/(key+".json");temp=dest.with_suffix(f".{os.getpid()}.tmp")
                temp.write_text(json.dumps(dict(case=key,success=bool(at),first_step=at,budget=budget,goal="rgb",model=args.tag,step=args.step)))
                os.replace(temp,dest)
            print(args.task,args.panel,len(group),sum(bool(n) for n in hits),flush=True)
        finally:
            for e in environments:e.close()
if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("tag");a.add_argument("step",type=int);a.add_argument("mode");a.add_argument("task",choices=["room","robot"])
    a.add_argument("panel");a.add_argument("count",type=int);a.add_argument("lane",type=int,default=0,nargs="?");a.add_argument("lanes",type=int,default=1,nargs="?")
    run(a.parse_args())
