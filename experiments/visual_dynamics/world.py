"""A local control-affine forecast in a learned state-dependent motor basis."""
import torch
from torch import nn
from torch.nn import functional as F
from representation import Observation

class World(nn.Module):
    def __init__(self,width=192):
        super().__init__()
        self.observer=Observation()
        self.dim=self.observer.dim
        self.width=width
        self.action_features=8
        self.enc=nn.Sequential(nn.Linear(self.dim*2,width),nn.LayerNorm(width),nn.SiLU(),
                               nn.Linear(width,width),nn.LayerNorm(width),nn.SiLU())
        self.action_embed=nn.Sequential(nn.Linear(20,48),nn.SiLU(),nn.Linear(48,4,bias=False))
        self.drift=nn.Linear(width,self.dim)
        self.response=nn.Linear(width,self.action_features*self.dim)
        for layer in [self.drift,self.response]:
            nn.init.normal_(layer.weight,std=.0007);nn.init.zeros_(layer.bias)
    def observe(self,rgb):
        return self.observer(rgb)
    def coefficients(self,previous,now):
        state=self.enc(torch.cat((now,(now-previous)*3),dim=-1))
        return self.drift(state),self.response(state).unflatten(-1,(self.action_features,self.dim))
    def motor(self,actions):
        raw=actions.flatten(-2)
        learned=self.action_embed(raw)-self.action_embed(torch.zeros_like(raw))
        return torch.cat((actions.mean(-2),learned),-1)
    def step(self,prev,z,actions):
        bias,coef=self.coefficients(prev,z)
        return z+bias+(self.motor(actions).unsqueeze(-2)@coef).squeeze(-2)
    def rollout(self,prev,now,actions):
        out=[]
        for u in actions.unbind(-3):
            nxt=self.step(prev,now,u)
            out.append(nxt);prev,now=now,nxt
        return torch.stack(out,-2)
    def candidates(self,prev,now,commands):
        """Evaluate many different motor tapes at the same observed state."""
        bias,coef=self.coefficients(prev,now)
        return (now+bias).unsqueeze(-2)+self.motor(commands)@coef
