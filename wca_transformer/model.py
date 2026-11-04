"""Shared temporal encoder and controlled county-attention variants."""
import math
import torch
from torch import nn
from src.heads import HurdleHead

VARIANTS = ('own', 'spatial', 'isotropic', 'upwind', 'wca')

class Transformer(nn.Module):
    def __init__(self, variant, threshold, static_dim=6, width=64, heads=4,
                 layers=2, dropout=0.1):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant, self.heads, self.width = variant, heads, width
        self.input = nn.Linear(8, width)
        self.position = nn.Parameter(torch.randn(1, 72, width) * .02)
        block = nn.TransformerEncoderLayer(width, heads, width*2, dropout,
                                           batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.context = nn.Linear(static_dim+4, width)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width*3)
        self.project = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,width*2),
                                nn.GELU(), nn.Dropout(dropout), nn.Linear(width*2,width))
        self.bias = nn.Sequential(nn.Linear(1 if variant=='isotropic' else 3, 16),
                                  nn.GELU(), nn.Linear(16, heads))
        self.head = HurdleHead(width, threshold)

    def forward(self, x, time, static, geometry=None, kernel=None):
        b,n,t,f = x.shape
        z = self.input(x.reshape(b*n,t,f)) + self.position[:,:t]
        z = self.temporal(z)[:,-1].reshape(b,n,self.width)
        context = torch.cat((static[None].expand(b,-1,-1),time[:,None].expand(-1,n,-1)), -1)
        z = z + self.context(context)
        q,k,v = self.qkv(self.norm(z)).chunk(3,-1)
        q,k,v = [a.reshape(b,n,self.heads,-1).transpose(1,2) for a in (q,k,v)]
        logits = q @ k.transpose(-1,-2) / math.sqrt(self.width//self.heads)
        if self.variant == 'own':
            logits = logits.masked_fill(~torch.eye(n,device=x.device,dtype=torch.bool), -torch.inf)
        elif self.variant == 'upwind':
            # Zero kernel entries stay excluded, including the shared twin-cell convention.
            logits = logits + kernel.log()[:,None]
        elif self.variant in ('wca','isotropic'):
            g = geometry[...,2:] if self.variant=='isotropic' else geometry
            logits = logits + self.bias(g/100).permute(0,3,1,2)
        attention = logits.softmax(-1)
        mixed = (self.dropout(attention) @ v).transpose(1,2).reshape(b,n,self.width)
        z = z + self.dropout(self.project(mixed))
        z = z + self.ff(z)
        return self.head(z)
