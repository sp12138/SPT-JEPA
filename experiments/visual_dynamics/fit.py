"""Each likelihood term uses only the frames and input controls of one physical recording."""
from pathlib import Path
import argparse,json,os,random,time
import numpy as np
import torch
from torch.nn import functional as F
from world import World

ROOT=Path.cwd()
RUN=ROOT/"runs/visual_dynamics_20261209"
DATA=ROOT/"runs/weak_prior_three_tasks_20261208/data"
DOMAINS=("pusht","tworoom","metaworld")

class Corpus:
    def __init__(self,name):
        source=DATA/name
        cache=RUN/"cache"/name
        for _ in range(900):
            if (cache/"ready.json").exists(): break
            time.sleep(2)
        else: raise TimeoutError(cache)
        self.z=torch.from_numpy(np.load(cache/"train.npy",mmap_mode="c")).cuda()
        n=len(self.z)
        self.u=torch.from_numpy(np.memmap(source/"commands.f32",mode="c",dtype="float32",shape=(n,5,4))).cuda()
        records=json.loads((source/"records.json").read_text())
        self.starts=torch.as_tensor(np.concatenate([np.arange(a+1,a+length-3) for a,length,source,ep in records if length>=5]),device="cuda")
    def sample(self,n,generator):
        start=self.starts[torch.randint(len(self.starts),(n,),generator=generator,device="cuda")]
        z=self.z[start[:,None]+torch.arange(-1,4,device="cuda")].float()
        u=self.u[start[:,None]+torch.arange(3,device="cuda")]
        return z,u

def loss(model,z,u,gen):
    prev=z[:,0];now=z[:,1:-1];target=z[:,2:]
    old=torch.where(torch.rand(len(z),1,generator=gen,device=z.device)<.25,z[:,1],prev)
    predicted=model.rollout(old,z[:,1],u)
    one=model.step(torch.cat((old[:,None],z[:,1:-2]),1),now,u)
    # A scalar per appearance in this recording balances small and large observed effects.
    unit=(target-now).unflatten(-1,(-1,15)).square().mean((1,3),keepdim=True).sqrt()+.035
    def error(x):
        normalized=(x-target).unflatten(-1,(-1,15))/unit
        return F.smooth_l1_loss(normalized,torch.zeros_like(normalized),reduction="none").mean((1,2,3))
    return (.5*(error(one)+error(predicted))).mean()

def main():
    ap=argparse.ArgumentParser();ap.add_argument("width",type=int);ap.add_argument("seed",type=int)
    ap.add_argument("--steps",type=int,default=8192);ap.add_argument("--resume",type=int,default=0)
    ap.add_argument("--batch",type=int,default=96);args=ap.parse_args()
    assert args.batch%3==0
    torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    gen=torch.Generator(device="cuda").manual_seed(740191+args.seed)
    model=World(args.width).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda t:min(1,(t+1)/96)/(1+t/32768)**.5)
    pools=[Corpus(n) for n in DOMAINS]
    out=RUN/"models"/f"local-w{args.width}-s{args.seed}";out.mkdir(exist_ok=True,parents=True)
    lock=(out/"train.lock").open("a");import fcntl;fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    meta=dict(version="local-v1",seed=args.seed,width=args.width,batch=args.batch)
    if args.resume:
        s=torch.load(out/f"step-{args.resume}"/"training.pt",map_location="cpu",weights_only=False)
        assert s["config"]==meta and s["step"]==args.resume
        model.load_state_dict(s["model"]);opt.load_state_dict(s["optimizer"]);sched.load_state_dict(s["scheduler"])
        torch.set_rng_state(s["cpu"]);torch.cuda.set_rng_state(s["gpu"]);gen.set_state(s["sampler"]);random.setstate(s["python"]);np.random.set_state(s["numpy"])
    elif any(out.glob("step-*")):raise FileExistsError(out)
    for step in range(args.resume+1,args.steps+1):
        parts=[p.sample(args.batch//3,gen) for p in pools];z,u=[torch.cat(v) for v in zip(*parts)]
        val=loss(model,z,u,gen);opt.zero_grad(set_to_none=True);val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True);opt.step();sched.step()
        if step==1 or step%256==0:print(step,float(val.detach()),flush=True)
        if step in (256,1024,4096,8192,16384,32768,args.steps) or (step>32768 and step%32768==0):
            tmp=out/f"writing-{os.getpid()}";tmp.mkdir()
            torch.save(model.state_dict(),tmp/"weights.pt")
            torch.save(dict(config=meta,step=step,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),sampler=gen.get_state(),python=random.getstate(),numpy=np.random.get_state()),tmp/"training.pt")
            (tmp/"ready.json").write_text(json.dumps(dict(**meta,step=step,parameters=sum(p.numel() for p in model.parameters()))));tmp.rename(out/f"step-{step}")
if __name__=="__main__":main()
