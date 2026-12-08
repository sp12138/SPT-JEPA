"""Position statistics of local appearance on an image. The basis is the same for every scene."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class Observation(nn.Module):
    def __init__(self):
        super().__init__()
        axis = torch.arange(64).float().add(.5).div(64).mul(2).sub(1)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        directions = torch.tensor([[1,0],[0,1],[1,1],[1,-1],[2,0],[0,2]],dtype=torch.float32)
        phase = math.pi * (x.flatten()[:,None]*directions[:,0] + y.flatten()[:,None]*directions[:,1])
        basis = torch.cat([x.flatten()[:,None],y.flatten()[:,None],phase.sin(),phase.cos()],1)
        self.register_buffer("basis",basis)
        self.register_buffer("levels",torch.arange(4).float())
        self.dim = 64*(basis.shape[1]+1)
    def forward(self,rgb):
        image = rgb.reshape(-1,*rgb.shape[-3:]).float()
        if image.shape[1] != 3: raise ValueError("expected channel-first RGB")
        if image.shape[-2:] != (64,64): image=F.interpolate(image,(64,64),mode="area")
        rgb = (image.flatten(2).transpose(1,2) / 85.).clamp(0,3)
        w = (1-(rgb[...,None]-self.levels).abs()).clamp_min(0)
        weight = (w[:,:,0,:,None,None]*w[:,:,1,None,:,None]*w[:,:,2,None,None,:]).flatten(2)
        mass = weight.sum(1)
        moments = weight.transpose(1,2) @ self.basis
        # Continuous shrinkage below one pixel avoids inventing a position for an absent appearance.
        moments = moments / (mass+1.)[:,:,None]
        measure = torch.cat([torch.log1p(mass).unsqueeze(-1)/6,moments],-1)
        return measure.flatten(1)
