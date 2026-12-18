import copy, math
import torch
from torch import nn
import torch.nn.functional as F

class SDJEPA(nn.Module):
    def __init__(self,n=6,h=128,spatial=True):
        super().__init__(); self.spatial=spatial; self.encoder=nn.Sequential(nn.Linear(2*n,h),nn.LayerNorm(h),nn.GELU(),nn.Linear(h,h)); self.target=copy.deepcopy(self.encoder); self.target.requires_grad_(False)
        self.key=nn.Linear(h,h); self.value=nn.Linear(h,h); self.query=nn.Parameter(torch.randn(h)*.02); self.pos=nn.Sequential(nn.Linear(3,h),nn.GELU(),nn.Linear(h,1)); self.predictor=nn.Sequential(nn.Linear(h,h),nn.LayerNorm(h),nn.GELU(),nn.Linear(h,h)); self.head=nn.Linear(h,n)
    def forward(self,context,mask,rel,valid):
        z=self.encoder(torch.cat([context,mask],-1)); score=(self.key(z)*self.query).sum(-1)/math.sqrt(z.shape[-1]);
        if self.spatial: score=score+self.pos(rel).squeeze(-1)
        score=score.masked_fill(~valid,-1e9); w=score.softmax(-1); pred=self.predictor((w.unsqueeze(-1)*self.value(z)).sum(1)); return pred,self.head(pred)
    @torch.no_grad()
    def update_target(self,m=.99):
        for p,t in zip(self.encoder.parameters(),self.target.parameters()): t.mul_(m).add_(p,alpha=1-m)
    def loss(self,context,mask,rel,valid,y,ym,pretrain):
        z,p=self(context,mask,rel,valid)
        supervised=(((p-y)**2)*ym).sum()/ym.sum().clamp(min=1)
        if not pretrain:return supervised
        with torch.no_grad(): target=self.target(torch.cat([y,ym],-1))
        latent=F.mse_loss(z,target); # anti-collapse regularization on online context embeddings
        online=self.encoder(torch.cat([context,mask],-1))[valid]; variance=F.relu(1-online.std(0,unbiased=False)).mean() if online.shape[0]>1 else z.new_tensor(0.)
        return latent+0.1*variance
