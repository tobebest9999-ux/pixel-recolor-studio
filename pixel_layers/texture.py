"""Adapt vote fusion to flattened art with little palette repetition."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch

from pathlib import Path
from .fusion import FusionSpec, CorrectionPolicy


def texture_weight(rgba):
    """Proportion of singly occurring visible colors. Pure palette art keeps its original votes."""
    colors=np.ascontiguousarray(rgba[rgba[...,3]>0]).view(np.uint32)
    _,counts=np.unique(colors,return_counts=True)
    fraction=(counts==1).sum()/max(1,colors.size)
    return float(np.clip((fraction-.12)/.48,0.,1.))


def texture_logits(texture,pixels,sem,guides,past):
    both=[torch.cat((t,t.flip(3))) for t in (pixels,guides,past)]
    a,b=texture(both[0],sem,both[1],both[2]).chunk(2)
    return .5*(a+b.flip(2))


def combine_texture(mode,base,model,pixels,guides,past,z,ids,texture,weight):
    if mode=='base':
        return base
    if mode=='raw':
        candidate=texture
    elif mode=='residual':
        candidate=.5*(base+texture)
    elif mode=='consensus':
        candidate=.45*base+.25*texture+.3*z[:,1:3].mean(1)
    elif mode in ('replace','mix','duo'):
        last=texture if mode!='mix' else .5*(texture+z[:,3])
        candidate=model(pixels,guides,past,torch.cat((z[:,:3],last[:,None]),1),ids)
        if mode=='duo':
            candidate=.5*(candidate+base)
    else:
        raise ValueError(mode)
    return torch.lerp(base,candidate,weight)


@dataclass(frozen=True)
class TextureSpec:
    base: FusionSpec
    checkpoint: Path
    strategy: str
    policy: CorrectionPolicy

    def is_file(self):
        return self.base.is_file() and self.checkpoint.is_file()


def load_texture(manifest,base,base_manifest):
    if not manifest.is_file() or not base:
        return None
    config=json.loads(manifest.read_text(encoding='utf8'))
    if config['base']!=hashlib.sha256(base_manifest.read_bytes()).hexdigest():
        raise ValueError('纹理适配与融合权重版本不一致。')
    step=config['step']
    if type(step)!=int or not 0<step<=100000:
        raise ValueError('无效的纹理模型配置。')
    path=manifest.parent/f'step-{step}.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=config['sha256']:
        raise ValueError('纹理模型校验失败。')
    chosen=config['selected']
    return TextureSpec(base,path,chosen['mode'],CorrectionPolicy(**chosen['policy']))
