"""Native-resolution interactive decoder. Shared by training and serving."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .click_model import SIZE, click_maps
from .model import block


def prompts(clicks):
    # Keep the first anchor independent of later corrections and encode the latest action.
    g = click_maps(clicks)
    x,y,add = clicks[-1]
    first = next((p for p in clicks if p[2]), clicks[-1])
    a = np.zeros((2,SIZE,SIZE),np.float32)
    a[0,first[1],first[0]] = 1.
    a[1,y,x] = 1. if add else -1.
    return np.concatenate((g,a))


def at_points(features, seeds):
    return seeds.flatten(2) @ features.flatten(2).transpose(1,2)


def similarity(features, seeds):
    unit = F.normalize(features,dim=1,eps=1e-5)
    prototype = F.normalize(at_points(unit,seeds),dim=2,eps=1e-5)
    return (prototype @ unit.flatten(2)).reshape(len(features),-1,*features.shape[-2:])


def color_affinity(rgb, seeds):
    colors = at_points(rgb,seeds.abs())
    delta = (rgb[:,None] - colors[...,None,None]).square().sum(2)
    return torch.cat((torch.exp(-12*delta),torch.exp(-1200*delta)),dim=1)


class DetailNet(nn.Module):
    """Predict one mask from a DINOv2 embedding, click history and native pixel evidence."""
    def __init__(self):
        super().__init__()
        self.register_buffer('axis',torch.linspace(-1,1,SIZE),persistent=False)
        # RGBA, six prompts, last selection, XY, four palette channels and a signed guide.
        self.start = block(18,24)
        self.halfres = block(24,48)
        self.quarter = block(48,96)
        self.semantic = nn.Sequential(nn.Conv2d(384,96,1,bias=False),nn.BatchNorm2d(96))
        self.deep = block(96,128)
        self.mix = block(128+96+2,96)
        self.mid = block(96+48,48)
        self.end = block(48+24,24)
        self.key = nn.Conv2d(24,24,1)
        self.head = nn.Sequential(nn.Conv2d(24+4+4+1+4,32,3,padding=1),
                                  nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,1,1))

    def forward(self,rgba,semantic,guides,previous):
        seeds = guides[:,4:6].abs()
        exact = torch.cat((guides[:,2:4],seeds),dim=1)
        xy = torch.stack(torch.meshgrid(self.axis,self.axis,indexing='ij')).expand(len(rgba),-1,-1,-1)
        palette = color_affinity(rgba[:,:3],seeds)
        signed = F.max_pool2d(guides[:,5:6].relu(),5,1,2)-F.max_pool2d((-guides[:,5:6]).relu(),5,1,2)
        inp = torch.cat((rgba,guides,previous,xy,palette,signed),1)
        a = self.start(inp.contiguous(memory_format=torch.channels_last))
        b = self.halfres(F.max_pool2d(a,2))
        c = self.quarter(F.max_pool2d(b,2))+self.semantic(semantic)
        context = self.deep(F.max_pool2d(c,2))
        links = similarity(c,F.max_pool2d(seeds,4))
        c = self.mix(torch.cat((F.interpolate(context,scale_factor=2),c,links),1))
        b = self.mid(torch.cat((F.interpolate(c,scale_factor=2),b),1))
        fine = self.end(torch.cat((F.interpolate(b,scale_factor=2),a),1))
        texture = similarity(self.key(fine),exact)
        return self.head(torch.cat((fine,texture,guides[:,:4],previous,palette),1))[:,0]
