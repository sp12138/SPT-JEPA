"""Cache the same source-only sensor for training and anonymous, unordered planning stills."""
import json,sys,time,os
from pathlib import Path
import numpy as np
import torch
from representation import Observation

ROOT=Path.cwd()
RUN=ROOT/"runs/visual_dynamics_20261209"
TRAIN=ROOT/"runs/weak_prior_three_tasks_20261208/data"

@torch.inference_mode()
def encode(source,out,model):
    temp=out.with_suffix(".writing.npy")
    arr=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float16,shape=(len(source),model.dim))
    for i in range(0,len(source),64):
        raw=torch.from_numpy(np.array(source[i:i+64],copy=True)).cuda().permute(0,3,1,2)
        arr[i:i+len(raw)]=model(raw).half().cpu().numpy()
    arr.flush();del arr;os.replace(temp,out)

def main(domain):
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    d=TRAIN/domain
    n=json.loads((d/"ready.json").read_text())["frames"]
    x=np.memmap(d/"frames.u8",dtype="uint8",mode="r",shape=(n,64,64,3))
    cache=RUN/"cache"/domain;cache.mkdir(parents=True,exist_ok=True)
    model=Observation().cuda()
    for k in ("train","stills","play-stills"):
        f=cache/(k+".npy")
        if f.is_file():continue
        if k=="train": source=x
        else:
            for _ in range(900):
                if (RUN/"maps/ready.json").is_file():break
                time.sleep(2)
            source=np.load(RUN/"maps"/(domain+"-"+k+".npy"),mmap_mode="r")
        encode(source,f,model);print(domain,k,len(source),model.dim,flush=True)
    (cache/"ready.json").write_text(json.dumps(dict(domain=domain,frames=n,dim=model.dim)))
if __name__=="__main__":main(sys.argv[1])
