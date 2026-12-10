"""A conditional, finite-rank transition law evaluated on arbitrary independently specified input programs."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def measurement(z):
    # Both outputs come from the same project's scratch visual encoder.
    return torch.cat((z[..., :192],z[..., 384:]),dim=-1)

def command(tape,read=None):
    # Only ticks actually executed before the requested observation enter the operator.
    if len(tape):
        features=F.adaptive_avg_pool1d(tape.T.unsqueeze(0),16)[0].T.flatten()
    else:
        features=tape.new_zeros(64)
    extra=tape.new_zeros(5)
    if read is not None:
        extra[:4]=read;extra[-1]=1
    return torch.cat((features,tape.new_tensor([math.log1p(len(tape))/math.log(161)]),extra))

class Transition(nn.Module):
    def __init__(self,width=128,rank=24):
        super().__init__()
        self.rank=rank;self.width=width
        self.scene=nn.Sequential(nn.Linear(384,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.spatial=nn.Sequential(nn.Conv2d(15,width//2,3,padding=1),nn.GroupNorm(4,width//2),nn.SiLU(),
                                   nn.Conv2d(width//2,width,3,padding=1))
        self.localbasis=nn.Sequential(nn.GroupNorm(4,width),nn.SiLU(),nn.Conv2d(width,2*12*rank,1))
        self.globalbasis=nn.Sequential(nn.LayerNorm(2*width),nn.SiLU(),nn.Linear(2*width,2*192*rank))
        self.motor=nn.Sequential(nn.Linear(70,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width),
                                 nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,rank))
        self.logscale=nn.Parameter(torch.tensor([-2.8,-4.3]))
    def basis(self,z):
        # [B,rank,D] for the location and scale of the conditional displacement.
        b=len(z);g=self.scene(z[:,:384])
        image=torch.cat((z[:,192:384].reshape(b,3,8,8),z[:,384:].reshape(b,12,8,8)),1)
        h=self.spatial(image)+g[:,:,None,None]
        small=self.globalbasis(torch.cat((g,h.mean((-1,-2))),-1)).reshape(b,2,self.rank,192)
        fine=self.localbasis(h).reshape(b,2,self.rank,12*8*8)
        return torch.cat((small,fine),-1)/math.sqrt(self.rank)
    def law(self,basis,motor):
        # [B,K,rank] motor waves can be shared across all views and observations.
        values=torch.einsum("bkr,bord->bkod",self.motor(motor),basis)
        offset=torch.cat((self.logscale[:1].expand(192),self.logscale[1:].expand(768)))
        mean=values[:,:,0]
        scale=.002+F.softplus(offset+values[:,:,1])
        return mean,scale
    def loss(self,start,end,words):
        d=measurement(end)-measurement(start)
        mean,scale=self.law(self.basis(start),words[:,None]);mean=mean[:,0];scale=scale[:,0]
        # Laplace log likelihood. Give coarse and fine measurements equal weight in every individual recording.
        nll=(mean-d).abs()/scale+scale.log()
        return .5*(nll[:,:192].mean(1)+nll[:,192:].mean(1))
