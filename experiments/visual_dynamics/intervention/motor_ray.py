"""Fit the geometry of visual rays so observed surface tracks agree with the input actually applied."""
import torch
from torch import nn
from torch.nn import functional as F

class MotorRay(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.feature=nn.Sequential(nn.Linear(90,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.refine=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,15))
        nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)
        self.register_buffer('scale',torch.tensor([.55,.55,.30]).reshape(1,1,3,1))

    def forward(self,scene,base):
        rgb=scene.float().flatten(2)/127.5-1
        feat=self.feature(torch.cat((rgb,base.flatten(2)),dim=-1))
        present=scene.flatten(2).any(2).float().unsqueeze(-1)
        shared=(present*feat).sum(1,keepdim=True)/present.sum(1,keepdim=True).clamp_min(1)
        return base+self.scale*self.refine(torch.cat((feat,shared.expand_as(feat)),-1)).reshape_as(base).tanh()*present[...,None]

    def risk(self,scene,base,proj,uv,vis,du,wt,kind,mode):
        A=self(scene,base);B,N=uv.shape[:2]
        # For each track a single free 3D point must explain every camera and both times.
        # The latent location is solved inside this movie; the same solve works with one view.
        m=A[:,None,None,:,:2,:4]-uv[...,None]*A[:,None,None,:,2:3,:4]
        m=m@proj[:,None,None,None]
        y=uv*(1+A[:,None,None,:,2:3,4])-A[:,None,None,:,:2,4]
        shift=torch.stack((torch.zeros_like(du),du),2)
        y=y-(m@shift[:,:,:,None,:,None]).squeeze(-1)
        M=(m*vis[...,None,None]).reshape(B,N,8,4);rhs=(y*vis[...,None]).reshape(B,N,8,1)
        eye=torch.eye(4,device=A.device)
        q=torch.linalg.solve(M.transpose(-2,-1)@M+.00010*eye,M.transpose(-2,-1)@rhs)[...,0]
        q=(q[:,:,None]+shift)@proj[:,None]
        hom=F.pad(q,(0,1),value=1.)
        zz=torch.einsum('bvij,bntj->bntvi',A,hom)
        pred=zz[...,:2]/(1+zz[...,2:3]).clamp_min(.22)
        gap=(pred-uv).square().sum(-1)
        rmse=(gap*vis).sum((2,3))/vis.sum((2,3)).clamp_min(1)
        err=.020*(rmse/.020**2).log1p()
        def group(k):
            w=wt*(kind==k);return (err*w).sum(1)/w.sum(1).clamp_min(1)
        modes={'joint':(1.,.55,1.25,.75),'tracks':(1.,0.,0.,1.5),'motion':(0.,.55,1.25,.75)}
        losses=torch.stack([group(i) for i in range(4)],1)
        return (losses*losses.new_tensor(modes[mode])).sum(-1)+.10*(A-base).square().mean((1,2,3)),losses
