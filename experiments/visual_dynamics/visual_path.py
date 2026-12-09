"""Conditional flow matching for a path of visual observations between its observed boundaries."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class PathBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = width // 32
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.project = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3*width),
                                nn.GELU(approximate="tanh"), nn.Linear(3*width, width))

    def forward(self, x):
        b,n,w = x.shape
        q,k,v = self.qkv(self.norm(x)).reshape(b,n,3,self.heads,-1).permute(2,0,3,1,4).unbind(0)
        x = x+self.project(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,w))
        return x+self.ff(x)


class VisualPath(nn.Module):
    def __init__(self, width=128, depth=4, features=192):
        super().__init__()
        self.inputs = nn.Linear(3*features+5, width)
        self.temporal = nn.Parameter(torch.randn(3, width)*0.02)
        self.layers = nn.Sequential(*(PathBlock(width) for _ in range(depth)))
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, features))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    @staticmethod
    def boundary(first,last):
        start = first.clamp_min(1.e-7).sqrt()
        end = last.clamp_min(1.e-7).sqrt()
        gap = end-start
        u = torch.arange(1,4,device=start.device,dtype=start.dtype)[None,:,None,None]*.25
        line = start[:,None]+u*gap[:,None]
        # Give every learned visual field its own spatial units, using this observation pair only.
        fields = gap.unflatten(-1,(-1,16))
        scale = (fields.square().mean(-1,keepdim=True)+.0064).sqrt().expand_as(fields).flatten(-2)
        return start,end,line,scale[:,None]

    @staticmethod
    def noise(start,generator):
        b,v,d = start.shape
        dx = torch.randn((b,4,v,d),generator=generator,device=start.device)
        if v==2:
            duplicated = (start[:,0]==start[:,1]).all(-1)
            dx[:, :, 1] = torch.where(duplicated[:,None,None], dx[:,:,0],dx[:,:,1])
        path = dx.cumsum(1)
        clock = torch.arange(1,4,device=start.device)[None,:,None,None]*.25
        return path[:,:3]-clock*path[:,-1:]

    def velocity(self,state,start,end,time,stride):
        b,k,v,d = state.shape
        angle = math.pi*time
        clock = torch.stack((time,angle.sin(),angle.cos(),(2*angle).sin(),stride.float().log2()/2),-1)
        inputs = torch.cat((state,start[:,None].expand(-1,k,-1,-1),end[:,None].expand(-1,k,-1,-1),
                            clock[:,None,None].expand(-1,k,v,-1)),-1)
        tokens = self.inputs(inputs)+self.temporal[None,:,None]
        return self.read(self.layers(tokens.flatten(1,2))).reshape(b,k,v,d)

    def training_loss(self, path, stride, generator):
        first,last,line,scale = self.boundary(path[:,0],path[:,-1])
        target = (path[:,1:-1].clamp_min(1.e-7).sqrt()-line)/scale
        base = self.noise(first,generator)
        time = torch.rand(len(path),generator=generator,device=path.device)
        state = base+(target-base)*time[:,None,None,None]
        speed = self.velocity(state,first,last,time,stride)
        return (speed-(target-base)).square().flatten(1).mean(-1)

    def propose(self, first,last,stride,generator,solver_steps=6,linear=False):
        start,end,line,scale = self.boundary(first,last)
        if linear:
            proposal = line
        else:
            state = self.noise(start,generator)
            for j in range(solver_steps):
                time = torch.full_like(stride,j/solver_steps,dtype=torch.float32)
                state = state+self.velocity(state,start,end,time,stride)/solver_steps
            proposal = line+scale*state
        # The sensor describes positive spatial masses with a fixed mass per learned channel.
        mass = proposal.clamp_min(.001).square().unflatten(-1,(-1,16))
        return (16*mass/mass.sum(-1,keepdim=True)).flatten(-2)
