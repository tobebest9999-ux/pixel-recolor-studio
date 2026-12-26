"""Shared feature-space fusion and bounded, directional click corrections."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .click_model import ClickUNet, SIZE
from .detail import DetailNet, color_affinity, prompts
from .model import block


@dataclass(frozen=True)
class FusionSpec:
    experts: tuple[Path, ...]
    detail: Path
    blend: Path
    strategy: str
    policy: "CorrectionPolicy"
    hashes: tuple[str, ...]

    def is_file(self):
        return all(p.is_file() for p in (*self.experts,self.detail,self.blend))


def combine(strategy,model,pixels,guides,past,z,ids):
    if strategy=='learned':
        return model(pixels,guides,past,z,ids)
    if strategy=='detail':
        return z[:,3]
    if strategy=='average':
        return z.mean(1)
    if strategy=='hybrid':
        return .7*model(pixels,guides,past,z,ids)+.3*z.mean(1)
    if strategy=='detail_mix':
        return .6*z[:,3]+.4*z[:,:3].mean(1)
    if strategy=='stack':
        return .5*model(pixels,guides,past,z,ids)+.5*z[:,3]
    raise ValueError(strategy)


def load_weights(net,path,device):
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval().to(device)


class Experts(nn.Module):
    """Run multiple lightweight decoders against the same pair of cached embeddings."""
    def __init__(self,paths,detail,device):
        super().__init__()
        self.ordinary=nn.ModuleList([load_weights(ClickUNet(),p,device) for p in paths])
        self.detail=load_weights(DetailNet(),detail,device)

    def forward(self,rgba,semantic,guides,past):
        both = [torch.cat((v,v.flip(3))) for v in (rgba,guides,past)]
        images,clicks,previous = both
        logits=[net(images,semantic,clicks[:,:4],previous) for net in self.ordinary]
        logits.append(self.detail(images,semantic,clicks,previous))
        scores=torch.stack(logits,1)
        l,r=scores.chunk(2)
        return (l+r.flip(3))*.5


def palette_ids(p):
    """Match identical RGBA values in one source only. Do not group by approximate shades."""
    color = np.ascontiguousarray(p).view(np.uint32)
    return np.unique(color.reshape(-1),return_inverse=True)[1].astype(np.int64).reshape(SIZE,SIZE)


def palette_context(values,ids):
    # A sprite may use one shade in several regions. Supply pooled evidence, never force a recolor.
    b,c,h,w=values.shape
    idx=ids.reshape(b,1,h*w)
    vals=values.flatten(2)
    totals=vals.new_zeros(b,c+1,h*w)
    data=torch.cat((vals,torch.ones_like(vals[:,:1])),1)
    index=idx.expand(-1,c+1,-1)
    totals.scatter_add_(2,index,data)
    grouped=totals.gather(2,index)
    counts=grouped[:,c:]
    return torch.cat((grouped[:,:c]/counts,torch.log1p(counts)/6),1).view(b,c+1,h,w)


class BlendNet(nn.Module):
    """Fuse expert logits with local boundaries, the previous mask and palette statistics."""
    def __init__(self):
        super().__init__()
        self.first=block(32,24)
        self.second=block(24,40)
        self.mid=block(40,64)
        self.mix=block(104,40)
        self.end=block(64,24)
        self.out=nn.Conv2d(24,1,1)
        self.register_buffer('axis',torch.linspace(-1,1,SIZE),persistent=False)

    def forward(self,pixels,guides,previous,logits,ids):
        probs=logits.sigmoid()
        votes=logits.clamp(-7,7)/7
        seed=guides[:,4:6].abs()
        color=color_affinity(pixels[:,:3],seed)
        pal=palette_context(torch.cat((probs,previous),1),ids)
        xy=torch.stack(torch.meshgrid(self.axis,self.axis,indexing='ij')).expand(len(pixels),-1,-1,-1)
        lo,hi=probs.amin(1,keepdim=True),probs.amax(1,keepdim=True)
        inp=torch.cat((pixels,guides,previous,votes,probs,color,pal,xy,hi-lo),dim=1)
        # The network sees both sharp single-pixel edges and contextual votes at 1/4 resolution.
        a=self.first(inp.contiguous(memory_format=torch.channels_last))
        b=self.second(F.max_pool2d(a,2))
        c=self.mid(F.max_pool2d(b,2))
        z=self.mix(torch.cat((b,F.interpolate(c,scale_factor=2)),1))
        z=self.end(torch.cat((a,F.interpolate(z,scale_factor=2)),1))
        return self.out(z)[:,0]+1.8*votes.mean(1)


def grid_step(rgba):
    """Detect lossless integer enlargement when all pixels agree on the lattice."""
    for size in (4,2):
        tiles=rgba.reshape(SIZE//size,size,SIZE//size,size,4)
        if np.all(tiles==tiles[:,:1,:,:1]):
            return size
    return 1


def align_grid(prob,step):
    if step<=1:
        return prob
    n=SIZE//step
    small=prob.reshape(n,step,n,step).mean((1,3))
    return small.repeat(step,0).repeat(step,1)


def first_mask(rgba,clicks,prob,threshold=.50):
    score=align_grid(prob,grid_step(rgba))
    out=(score>=threshold)&(rgba[...,3]>0)
    for x,y,positive in clicks:
        out[y,x]=positive
    return out


@dataclass(frozen=True)
class CorrectionPolicy:
    initial: float = .5
    confidence: float = .66
    distance_cost: float = .12
    later_cost: float = .10
    color_radius: int = 2
    color_threshold: int = 32


def adjust(rgba,clicks,previous,protected,prob,*,scope='auto',color_assist=True,policy=CorrectionPolicy()):
    """Only change a connected island seeded by the latest click. Never flip the other direction."""
    x,y,add=clicks[-1]
    if not previous.any():
        out=first_mask(rgba,clicks,prob,policy.initial)
        out[protected]=False
        out[y,x]=add
        return out
    if previous[y,x]==add:
        return previous.copy()
    yy,xx=np.ogrid[:SIZE,:SIZE]
    d2=(xx-x)**2+(yy-y)**2
    radius=3 if scope=='fine' else 18
    legal=(rgba[...,3]>0)&(previous!=add)&~protected&(d2<=radius**2)
    # Older votes are barriers, even if explicit color assist is disabled.
    for px,py,prior in clicks[:-1]:
        legal[py,px]=False
        if prior!=add:
            legal &= d2<=(xx-px)**2+(yy-py)**2
    step=grid_step(rgba)
    score=align_grid(prob if add else 1-prob,step)
    if scope=='auto':
        limit=policy.confidence+policy.distance_cost*np.minimum(d2/100.,1.)
        if len(clicks)>2:
            limit=limit+policy.later_cost
        eligible=score>=np.minimum(limit,.99)
    else:
        eligible=score>=.5
    if color_assist:
        rgb=rgba[:,:,:3].astype(np.int32)
        diff=np.sum((rgb-rgb[y,x])**2,axis=2)
        if scope=='auto':
            near=(d2<=policy.color_radius**2)&(diff<=policy.color_threshold**2)
            eligible |= near & ((score>.25)|(diff==0))
        else:
            eligible |= (d2<=25)&(diff<=55**2)
    if step>1:
        # Keep the clicked source texel intact when the PNG is an exact enlargement.
        eligible |= (xx//step==x//step)&(yy//step==y//step)
    candidates=eligible&legal
    out=previous.copy()
    out[y,x]=add
    candidates[y,x]=False
    pending=[(x,y)]
    while pending:
        px,py=pending.pop()
        for j in range(max(0,py-1),min(SIZE,py+2)):
            for i in range(max(0,px-1),min(SIZE,px+2)):
                if candidates[j,i]:
                    out[j,i]=add
                    candidates[j,i]=False
                    pending.append((i,j))
    return out
