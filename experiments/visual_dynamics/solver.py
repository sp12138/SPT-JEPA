"""Adapter to the pinned public PushT evaluator. Only the RGB history and goal reach the model."""
from pathlib import Path
import json,os
import torch
from torch.nn import functional as F
from planning import Planner, bank
from world import World
from stable_worldmodel.planning.solver import CEMSolver

def unnormalize(x):
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return ((x*std+mean)*255).clamp(0,255)

class VisualSolver(CEMSolver):
    @torch.inference_mode()
    def solve(self,info_dict,init_action=None):
        root=Path(os.environ["SPT_WORKSPACE"])
        if not hasattr(self,"controller_model"):
            ck=Path(os.environ["SPT_VISUAL_CK"])
            width=json.loads((ck/"ready.json").read_text())["width"]
            self.controller_model=World(width).cuda().eval().requires_grad_(False)
            self.controller_model.load_state_dict(torch.load(ck/"weights.pt",map_location="cpu",weights_only=True))
            self.method=os.environ["SPT_VISUAL_MODE"]
            self.atlas=bank(root/"runs/visual_dynamics_20261209/cache",self.method=="metric-play") if self.method.startswith("metric") else None
            c=json.loads((root/"data/pusht-lance-full-v1/dataset_card.json").read_text())
            self.raw_mean=torch.tensor(c["action_mean"],device="cuda");self.raw_std=torch.tensor(c["action_std"],device="cuda")
        model=self.controller_model
        x=info_dict["pixels"].cuda();g=info_dict["goal"].cuda()
        now=model.observe(unnormalize(x[:,-1]));goal=model.observe(unnormalize(g[:,-1]))
        hist=model.observe(unnormalize(x[:,max(0,x.shape[1]-2)]))
        planner=Planner(model,now,goal,self.atlas,2,self.method);planner.previous=hist
        steps=[]
        for _ in range(self.horizon):
            old=planner.previous
            act=planner.choose(now);tape=act.unsqueeze(1).expand(-1,self._config.action_block,-1)
            steps.append(((tape[:,:,:2]-self.raw_mean)/self.raw_std).flatten(1))
            now=model.step(old,now,tape)
        acts=torch.stack(steps,1).cpu()
        return dict(actions=acts,mean=[acts],var=[],costs=[])
