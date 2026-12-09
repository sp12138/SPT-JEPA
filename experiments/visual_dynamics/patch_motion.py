"""Learn patch identity from image transformations and predict its displacement from factual motor inputs."""
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(os.environ.get("SPT_WORKSPACE",Path.cwd()))
RUN=ROOT/"runs/visual_dynamics_20261209"
STUDY=RUN/"visual-bridge-study"


class SpatialBlock(nn.Module):
    def __init__(self,w,dilation):
        super().__init__()
        self.layers=nn.Sequential(nn.GroupNorm(8,w),nn.SiLU(),nn.Conv2d(w,w,3,padding=dilation,dilation=dilation),
                                  nn.GroupNorm(8,w),nn.SiLU(),nn.Conv2d(w,w,1))
    def forward(self,x):
        return x+self.layers(x)


class PatchMotion(nn.Module):
    def __init__(self,width=96):
        super().__init__()
        self.width=width
        self.sensor=nn.Sequential(nn.Conv2d(3,width//2,5,2,2),nn.GroupNorm(4,width//2),nn.SiLU(),
                                  nn.Conv2d(width//2,width,3,2,1),SpatialBlock(width,1),SpatialBlock(width,2),
                                  SpatialBlock(width,1),nn.GroupNorm(8,width))
        self.identity=nn.Linear(width,32,bias=False)
        self.scene=nn.Sequential(nn.Linear(16*width,width),nn.LayerNorm(width),nn.SiLU())
        self.site=nn.Sequential(nn.Linear(2*width+2,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.control=nn.Sequential(nn.Linear(41,width),nn.SiLU(),nn.Linear(width,2*width))
        self.motion=nn.Sequential(nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,2))
        nn.init.normal_(self.motion[-1].weight,std=.002);nn.init.zeros_(self.motion[-1].bias)
        grid=(torch.arange(16)+.5)/8-1
        y,x=torch.meshgrid(grid,grid,indexing="ij");xy=torch.stack((x,y),-1).reshape(256,2)
        self.register_buffer("xy",xy)
        self.register_buffer("distance",(xy[:,None]-xy[None]).square().sum(-1))

    def see(self,image):
        shape=image.shape[:-3]
        x=image.reshape(-1,*image.shape[-3:]).float()
        if x.shape[-2:]!=(64,64):x=F.interpolate(x,(64,64),mode="area")
        return self.sensor(x/127.5-1).flatten(2).transpose(1,2).reshape(*shape,256,self.width)

    def keys(self,tokens):
        return F.normalize(self.identity(tokens).float(),dim=-1)

    def correspondence(self,a,b):
        ka,kb=self.keys(a),self.keys(b)
        score=(ka@kb.transpose(-1,-2))/.055-1.25*self.distance
        # A point should be recognizable from both ends. The self match removes a stationary appearance offset.
        affinity=(score+score.log_softmax(-2)).softmax(-1)
        auto=(ka@ka.transpose(-1,-2))/.055-1.25*self.distance
        auto=(auto+auto.log_softmax(-2)).softmax(-1)
        shift=(affinity-auto)@self.xy
        similarity=(ka*kb).sum(-1)
        information=1+((affinity*affinity.clamp_min(1e-12).log()).sum(-1)/math.log(256))
        changed=(1-similarity).clamp_min(0)*information
        weight=.1+changed/changed.mean(-1,keepdim=True).clamp_min(.005)
        return shift,weight

    def context(self,tokens):
        b=len(tokens)
        raw=tokens.transpose(1,2).reshape(b,self.width,16,16)
        glob=self.scene(F.avg_pool2d(raw,4).flatten(1))
        return self.site(torch.cat((tokens,glob[:,None].expand_as(tokens),self.xy[None].expand(b,-1,-1)),-1))

    def motion_after(self,context,tape):
        # tape [B,K,T,4], ordered as it was actually applied; time is measured in native actions.
        b,k,t,_=tape.shape
        basis=F.interpolate(tape.reshape(b*k,t,4).transpose(1,2),size=10,mode="linear",align_corners=False)
        clock=basis.new_full((b*k,1),math.log2(t/5+1))
        gamma,beta=self.control(torch.cat((basis.flatten(1),clock),1)).view(b,k,-1).chunk(2,-1)
        states=F.silu(context[:,None]*(1+gamma[:,:,None])+beta[:,:,None])
        return 2*self.motion(states).tanh()

    def registration_loss(self,original,raw,rng):
        # Independently translate each photograph. Interior correspondence labels are exact, including subpatch shifts.
        b=len(raw);dev=raw.device
        offset=(torch.rand(b,2,device=dev,generator=rng)-.5)*.65
        theta=torch.eye(2,3,device=dev)[None].repeat(b,1,1)
        theta[:,:,2]=offset
        grid=F.affine_grid(theta,raw.shape,align_corners=False)
        warped=F.grid_sample(raw.float(),grid,padding_mode="border",align_corners=False)
        gain=.85+.3*torch.rand((b,3,1,1),device=dev,generator=rng)
        warped=(warped*gain).clamp(0,255)
        ka=self.keys(original);kb=self.keys(self.see(warped))
        logits=(ka@kb.transpose(-1,-2))/.07
        desired=self.xy[None]-offset[:,None]
        valid=(desired.abs()<.91).all(-1)
        px=((desired+1)*8-.5).clamp(0,15)
        xy0=px.floor().long();frac=px-xy0
        logp=logits.log_softmax(-1)
        losses=logp.new_zeros(b,256)
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            pos=(xy0[...,1]+dy).clamp_max(15)*16+(xy0[...,0]+dx).clamp_max(15)
            mass=(frac[...,0] if dx else 1-frac[...,0])*(frac[...,1] if dy else 1-frac[...,1])
            losses-=mass*logp.gather(-1,pos[...,None]).squeeze(-1)
        return (losses*valid).sum(-1)/valid.sum(-1).clamp_min(1)

    def objective(self,raw,future,actions,rng):
        x,y=self.see(raw),self.see(future)
        keys,targets=self.keys(x),self.keys(y)
        logits=(keys@targets.transpose(-1,-2))/.055-1.25*self.distance
        there,back=logits.softmax(-1),logits.softmax(-2)
        roundtrip=(there*back).sum(-1).clamp_min(1e-8)
        cycle=-roundtrip.log().mean(-1)
        with torch.no_grad():shift,weight=self.correspondence(x,y)
        predicted=self.motion_after(self.context(x),actions[:,None])[:,0]
        # Error in units of one spatial patch prevents small actions vanishing from the predictive loss.
        track=F.smooth_l1_loss(8*predicted,8*shift,reduction="none").sum(-1)
        motion=(track*weight).sum(-1)/weight.sum(-1)
        registration=self.registration_loss(x,raw,rng)
        return motion+registration+.25*cycle,(motion,registration,cycle)


class PatchLaw(PatchMotion):
    def __init__(self,width=128):
        super().__init__(width)
        self.law=nn.Sequential(nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,62))
        cells=torch.arange(256)
        coord=torch.stack((cells%16,cells//16),-1)
        self.register_buffer("bins",coord[None]-coord[:,None]+15)
        self.register_buffer("allowed",F.one_hot(self.bins,31).any(1).unsqueeze(0))

    def observation(self,start,end):
        k=self.keys(start);q=self.keys(end)
        sim=(k@q.transpose(-1,-2))/.055-1.25*self.distance
        joint=(sim+sim.log_softmax(-2)).softmax(-1)
        b,n,_=joint.shape
        hist=joint.new_zeros((b,n,2,31))
        for axis in (0,1):
            hist[:,:,axis].scatter_add_(-1,self.bins[None,:,:,axis].expand(b,-1,-1),joint)
        return hist

    @staticmethod
    def relevance(target,stationary):
        mean=.5*(target+stationary)
        def kl(p):
            return (p*(p.clamp_min(1.e-9).log()-mean.clamp_min(1.e-9).log())).sum(-1).mean(-1)
        info=(.5*(kl(target)+kl(stationary))).clamp_min(0)
        return .1+info/info.mean(-1,keepdim=True).clamp_min(.005)

    def logprob(self,ctx,tape):
        import math
        b,k,t,_=tape.shape
        basis=F.interpolate(tape.reshape(b*k,t,4).transpose(1,2),size=10,mode="linear",align_corners=False)
        clock=basis.new_full((b*k,1),math.log2(t/5+1))
        gamma,beta=self.control(torch.cat((basis.flatten(1),clock),1)).view(b,k,-1).chunk(2,-1)
        z=F.silu(ctx[:,None]*(1+gamma[:,:,None])+beta[:,:,None])
        logits=self.law(z).float().unflatten(-1,(2,31))
        return logits.masked_fill(~self.allowed[:,None],-100).log_softmax(-1)

    def factual_loss(self,a,b,u):
        with torch.no_grad():
            x,y=self.see(a),self.see(b)
            truth=self.observation(x,y);still=self.observation(x,x)
            weight=self.relevance(truth,still)
        pred=self.logprob(self.context(x),u[:,None])[:,0]
        nll=-(truth*pred).sum(-1).mean(-1)
        return (nll*weight).sum(-1)/weight.sum(-1)
