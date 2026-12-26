"""Lazy, application-local image features for the interactive decoders."""
import hashlib
import json
import threading

import numpy as np
import torch

from .repair import RepairSpec, RepairNet, apply_repair
from .texture import TextureSpec, texture_weight, texture_logits, combine_texture
from .detail import DetailNet
from .click_model import BACKBONE_SHA256, dino_features, load_encoder, normalize_rgba
from .fusion import (BlendNet, CorrectionPolicy, Experts, FusionSpec, adjust, combine, load_weights,
                     palette_ids, prompts, first_mask)


class ImageFeatures:
    """Retain one image per orientation mode and share a single frozen encoder."""
    def __init__(self,backbone):
        self.path=backbone
        self.encoder=None
        self.cache={}
        self.lock=threading.Lock()
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(min(4,torch.get_num_threads()))

    @torch.inference_mode()
    def get(self,rgba,mirror,*,detail=False):
        key=hashlib.sha256(rgba).digest()
        with self.lock:
            if self.encoder is None:
                with self.path.open('rb') as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=BACKBONE_SHA256:
                        raise ValueError('DINOv2 权重文件的校验值不匹配。')
                self.encoder=load_encoder(self.path,self.device)
            slot=(mirror, detail)
            record=self.cache.get(slot)
            if record is None or record[0]!=key:
                pixels=normalize_rgba(torch.from_numpy(rgba[None]),self.device)
                images=torch.cat((pixels,pixels.flip(3))) if mirror else pixels
                sem=dino_features(self.encoder,images,detail=True) if detail else dino_features(self.encoder,images)
                record=(key,images,sem)
                self.cache[slot]=record
            return record[1:]


def deployment(manifest,experts):
    """Only local numbered checkpoints under two fixed folders are eligible."""
    if not manifest.is_file():
        return None
    config=json.loads(manifest.read_text(encoding='utf8'))
    steps=config['steps']
    if len(steps)!=2 or any(type(n)!=int or not 0<n<=100000 for n in steps):
        raise ValueError('无效的融合模型配置。')
    selected=config['selected']
    detail=manifest.parent/'detail'/f'step-{steps[0]}.pt'
    blend=manifest.parent/'blend'/f'step-{steps[1]}.pt'
    spec=FusionSpec(tuple(experts),detail,blend,selected['strategy'],
                    CorrectionPolicy(**selected['policy']),tuple(config['hashes']))
    if not spec.is_file():
        return None
    for p,expected in zip((*spec.experts,spec.detail,spec.blend),spec.hashes,strict=True):
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'融合模型文件校验失败 {p.parent.name}/{p.name}')
    return spec


class FusionPredictor:
    def __init__(self,spec,features):
        self.features=features
        self.repair=spec if isinstance(spec,RepairSpec) else None
        self.corrector=None
        if self.repair:
            self.corrector=load_weights(RepairNet(),spec.checkpoint,features.device)
            spec=spec.base
        self.adapter=spec if isinstance(spec,TextureSpec) else None
        self.texture=None
        if self.adapter:
            self.texture=load_weights(DetailNet(),spec.checkpoint,features.device)
            spec=spec.base
        self.spec=spec
        self.experts=Experts(spec.experts,spec.detail,features.device).eval()
        self.model=load_weights(BlendNet(),spec.blend,features.device)
        self.lock=threading.Lock()

    @torch.inference_mode()
    def predict(self,rgba,clicks,previous,protected,scope,color_assist,choices=None,review=None,*,detail=False):
        x,y,add=clicks[-1]
        if previous.any() and previous[y,x]==add:
            return previous.copy()
        device=self.features.device
        images,sem=self.features.get(rgba,True,detail=True) if detail else self.features.get(rgba,True)
        pixels=images[:1]
        ids=torch.from_numpy(palette_ids(rgba)[None]).to(device)
        guides=torch.from_numpy(prompts(clicks)[None]).to(device)
        past=torch.from_numpy(previous[None,None]).to(device=device,dtype=torch.float32)
        with self.lock:
            scores=self.experts(pixels,sem,guides,past)
            out=combine(self.spec.strategy,self.model,pixels,guides,past,scores,ids)
            policy=self.spec.policy
            weight=texture_weight(rgba) if self.adapter else 0.
            variants=[scores[0]]
            if weight>0:
                tex=texture_logits(self.texture,pixels,sem,guides,past)
                variants.extend((out,tex))
                policy=self.adapter.policy
                out=combine_texture(self.adapter.strategy,out,self.model,pixels,guides,
                                    past,scores,ids,tex,weight)
            prob=out[0].sigmoid().cpu().numpy()
            if scope == 'guided' and self.repair and previous.any():
                # Use the local head for weak votes near the correction, retain distant decisions.
                if weight == 0:
                    tex = texture_logits(self.texture, pixels, sem, guides, past)
                base = variants[1] if weight > 0 else out
                repair = apply_repair(self.corrector, pixels, guides, past, scores, base,
                                      tex, [clicks], prob[None])[0]
                yy, xx = np.ogrid[:64, :64]
                distance = np.hypot(yy - y, xx - x)
                mix = .65 * np.clip(1 - distance / 12, 0, 1)
                prob = prob + mix * (repair - prob)
                policy = CorrectionPolicy(policy.initial, .57, .27, .02, 2, 30)
                scope = 'auto'
            elif self.repair and weight>0 and previous.any() and scope=='auto':
                prob=apply_repair(self.corrector,pixels,guides,past,scores,variants[1],
                                  tex,[clicks],prob[None])[0]
                policy=self.repair.policy
            if choices is not None:
                options=torch.cat(variants).sigmoid().cpu().numpy()
        if not np.isfinite(prob).all():
            raise ValueError('选区结果无效。')
        if review is not None:
            # Raw score margin, not a calibrated probability of correctness.
            review.append(np.abs(prob - .5) <= .20)
        result=adjust(rgba,clicks,previous,protected,prob,scope=scope,color_assist=color_assist,
                      policy=policy)
        if choices is not None:
            choices.extend(alternatives(rgba,clicks,result,protected,options))
        return result


def alternatives(rgba,clicks,primary,protected,options):
    """Expose at most two materially different first-click interpretations, no target data."""
    count=int(primary.sum())
    candidates=[]
    for prob in options:
        candidate=first_mask(rgba,clicks,prob)&~protected
        size=int(candidate.sum())
        if size<max(4,.24*count) or size>max(32,3.5*count):
            continue
        if (candidate^primary).sum()<max(5,.065*count):
            continue
        intersection=(candidate&primary).sum()
        if intersection<.45*min(size,count):
            continue
        candidates.append(candidate)
    kept=[]
    for _ in range(2):
        if not candidates:
            break
        def difference(m):
            return min(float((m^k).sum()/(m|k).sum()) for k in [primary,*kept])
        candidate=max(candidates,key=difference)
        if difference(candidate)<.065:
            break
        kept.append(candidate)
    return kept
