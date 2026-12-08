"""Find a path under the motor-induced local metric, then execute only its first control."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

def squared(x):
    return x.square().sum(-1)

class Planner:
    def __init__(self,model,initial,goal,anchors,action_dim,mode="metric"):
        self.model=model; self.goal=goal; self.action_dim=action_dim; self.mode=mode
        self.previous=initial.clone()
        # Only motor bounds and their number come from the actuator interface.
        self.probes=self.make_probes(action_dim,initial.device)
        self.nodes=[];self.values=[]
        for z,g in zip(initial,goal):
            nodes=self.landmarks(z,g,anchors) if mode.startswith("metric") else g[None]
            self.nodes.append(nodes)
            self.values.append(self.distances(nodes) if len(nodes)>1 else g.new_zeros(1))
        self.nodes=torch.stack(self.nodes);self.values=torch.stack(self.values)
    @staticmethod
    def make_probes(d,device):
        q=2*torch.quasirandom.SobolEngine(d,scramble=True,seed=34171).draw(128).to(device)-1
        eye=torch.eye(d,device=device)
        return F.pad(torch.cat([q,eye,-eye,eye*0],0),(0,4-d))
    def landmarks(self,z,g,bank):
        # Source/goal are images. The unordered chart carries no actions or adjacency.
        mass=(bank[:,::15]-z[None,::15]).square().mean(-1)+(bank[:,::15]-g[None,::15]).square().mean(-1)
        subset=bank[mass.topk(min(640,len(bank)),largest=False).indices]
        along=torch.lerp(z.expand(9,-1),g.expand(9,-1),torch.linspace(0,1,9,device=z.device)[:,None])
        index=torch.cdist(along,subset).topk(min(32,len(subset)),largest=False).indices.flatten().unique()
        candidates=subset[index]
        selected=[g,z]
        margin=torch.cdist(candidates,torch.stack(selected)).amin(1)
        for _ in range(min(62,len(candidates))):
            chosen=candidates[margin.argmax()]; selected.append(chosen)
            margin=torch.minimum(margin,torch.linalg.vector_norm(candidates-chosen,dim=-1))
        # Pad graph size across independently planned episodes.
        while len(selected)<64:selected.append(g)
        return torch.stack(selected)
    def geometry(self,old,z):
        b,coef=self.model.coefficients(old,z)
        d=self.action_dim
        axes=F.pad(torch.eye(d,device=z.device),(0,4-d))
        tape=axes[:,None,:].expand(d,5,4)
        design=(self.model.motor(tape)-self.model.motor(-tape))*.5
        j=design@coef
        gram=j@j.transpose(-1,-2)
        reg=.025*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(.001)
        inv=torch.linalg.inv(gram+reg[...,None,None]*torch.eye(d,device=z.device))
        return b,j,inv,reg
    @staticmethod
    def length(delta,j,inv,reg):
        dot=delta@j.transpose(-1,-2)
        projected=((dot@inv)*dot).sum(-1)
        return ((squared(delta)-projected).clamp_min(0)/reg[...,None]).clamp_min(1e-8).sqrt()
    def distances(self,nodes):
        _,j,inv,reg=self.geometry(nodes,nodes)
        delta=nodes[None,:,:]-nodes[:,None,:]
        cost=self.length(delta,j,inv,reg)
        cost=1.+cost
        cost.fill_diagonal_(0)
        val=cost[:,0]
        for _ in range(7): val=torch.minimum(val,(cost+val[None,:]).amin(-1))
        return val
    def controls(self,now,previous):
        bias,j,inv,reg=self.geometry(previous,now)
        delta=self.nodes-now[:,None,:]
        travel=self.length(delta,j,inv,reg)
        v=self.values
        # Exclude the nearest already-achieved vertex when taking a control step.
        near=(travel<1.0) & (torch.arange(travel.shape[1],device=now.device)[None,:]!=0)
        total=(travel+v).masked_fill(near,torch.inf)
        # With a node at the current state the triangle inequality can otherwise favor standing still.
        select=total.argmin(-1)
        target=self.nodes[torch.arange(len(now),device=now.device),select]
        demand=target-now-bias
        direction=(inv@(j@demand[:,:,None])).squeeze(-1)
        direction=direction/direction.abs().amax(-1,keepdim=True).clamp_min(1)
        trials=torch.cat([self.probes[None,:,:].expand(len(now),-1,-1),F.pad(direction,(0,4-self.action_dim))[:,None,:]],dim=1)
        cmd=trials.unsqueeze(-2).expand(-1,-1,5,-1)
        pred=self.model.candidates(previous,now,cmd)
        # One actuator can have very little visible effect in some states.
        # The whole model, including its nonlinear action lift, scores the command.
        cost=self.length(target[:,None,:]-pred,j,inv,reg)
        idx=cost.argmin(-1)
        return trials[torch.arange(len(now),device=now.device),idx]
    def choose(self,now):
        action=self.controls(now,self.previous);self.previous=now
        return action
def bank(root,play=False):
    arrays=[]
    for task in ("pusht","tworoom","metaworld"):
        filename="play-stills.npy" if play else "stills.npy"
        arrays.append(torch.from_numpy(np.load(Path(root)/task/filename)).cuda().float())
    return torch.cat(arrays)
