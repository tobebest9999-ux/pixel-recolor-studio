"""Native click decoder with separate DINO and Qwen projections and spatial gates."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .model import block
from .detail import prompts,color_affinity,similarity


class DualNet(nn.Module):
    def __init__(self,mode='gate'):
        super().__init__()
        self.mode=mode
        self.d=nn.Sequential(nn.BatchNorm2d(384),nn.Conv2d(384,48,1),nn.BatchNorm2d(48),nn.SiLU())
        self.q=nn.Sequential(nn.BatchNorm2d(1024),nn.Conv2d(1024,48,1),nn.BatchNorm2d(48),nn.SiLU())
        self.inp=block(19,24)
        self.down=block(24,40)
        self.local=block(40,64)
        self.gate=nn.Conv2d(64+96+4,2,1)
        self.fuse=block(64+48+4,72)
        self.context=block(72,96)
        self.a=block(96+72,64)
        self.b=block(64+40,40)
        self.c=block(40+24,24)
        self.out=nn.Sequential(nn.Conv2d(24+4+4+1+4,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,1,1))
        self.register_buffer('xy',torch.stack(torch.meshgrid(*[torch.linspace(-1,1,64)]*2,indexing='ij')),persistent=False)

    def forward(self,rgba,features,guides,past):
        seeds=guides[:,4:6].abs()
        colors=color_affinity(rgba[:,:3],seeds)
        edge=F.max_pool2d(rgba[:,:3],3,1,1)+F.max_pool2d(-rgba[:,:3],3,1,1)
        edge=edge.amax(1,keepdim=True)
        sign=F.avg_pool2d(guides[:,5:6],5,1,2)*25
        x=torch.cat([rgba,guides,past,colors,self.xy.expand(len(rgba),-1,-1,-1),edge,sign],1)
        a=self.inp(x.contiguous(memory_format=torch.channels_last))
        b=self.down(F.max_pool2d(a,2))
        c=self.local(F.max_pool2d(b,2))
        zeros=c[:,:48]*0
        d=self.d(features[:,:384]) if self.mode not in ('pixel','qwen') else zeros
        q=self.q(features[:,384:]) if self.mode not in ('pixel','dino') else zeros
        guide=F.max_pool2d(seeds,4)
        affinity=torch.cat([similarity(d,guide),similarity(q,guide)],1)
        if self.mode=='gate':
            w=self.gate(torch.cat([c,d,q,affinity],1)).softmax(1)
            merged=w[:,:1]*d+w[:,1:]*q
        else:
            merged=(d+q)*(.5 if self.mode=='both' else 1.)
        c=self.fuse(torch.cat([c,merged,affinity],1))
        z=self.context(F.max_pool2d(c,2))
        z=self.a(torch.cat([F.interpolate(z,scale_factor=2),c],1))
        z=self.b(torch.cat([F.interpolate(z,scale_factor=2),b],1))
        z=self.c(torch.cat([F.interpolate(z,scale_factor=2),a],1))
        sim=similarity(z,torch.cat([guides[:,2:4],seeds],1))
        return self.out(torch.cat([z,sim,colors,past,guides[:,:4]],1))[:,0]


class DualPredictor:
    def __init__(self,folder,features):
        import json,hashlib,threading
        from vision_features import QwenVision
        meta=json.loads((folder/'deployment.json').read_text('utf8'))
        path=folder/'gate.pt'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError('双模型权重校验失败')
        policy=folder/'policy.json'
        if policy.is_file():
            from .fusion import CorrectionPolicy
            calibration=json.loads(policy.read_text(encoding='utf8'))
            if calibration['source']==meta['sha256']:
                self.policy=CorrectionPolicy(**calibration['selected']['policy'])
        self.features=features
        self.device=features.device
        self.net=DualNet().eval()
        self.net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.net.to(self.device)
        self.qwen=QwenVision()
        self.cache=None
        self.lock=threading.Lock()

    @torch.inference_mode()
    def encode(self,image):
        import hashlib
        with self.lock:
            key=hashlib.sha256(image).digest()
            if not self.cache or self.cache[0]!=key:
                pix,d=self.features.get(image,True)
                q=torch.from_numpy(self.qwen(image)).permute(2,0,1)[None].to(self.device)
                self.cache=(key,pix[:1],torch.cat([d[:1],q],1))
            return self.cache[1:]

    @torch.inference_mode()
    def prob(self,image,points,previous):
        pix,features=self.encode(image)
        with self.lock:
            g=torch.from_numpy(prompts(points)[None]).to(self.device)
            p=torch.from_numpy(previous[None,None]).float().to(self.device)
            prob=self.net(pix,features,g,p).sigmoid()[0].cpu().numpy()
            if not np.isfinite(prob).all():
                raise ValueError('无效的双模型预测')
            return prob
